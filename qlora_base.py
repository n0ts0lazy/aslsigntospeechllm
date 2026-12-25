"""Seal the requested LoRA parent only after the full validation journal is complete."""
from collections import defaultdict
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import shutil
import sqlite3

from filelock import FileLock

from control import ROOT, RUN
from epoch_bleurt import FULL, OUTPUT, epoch_signature, publish, validate_predictions
from epochs import digest, publish as commit_file
from full_data import VAL

BASE = ROOT / "preserved_weight" / "v2_base"
RULE = "epoch18_if_strict_best_else_epoch15"


def choose(rows):
    if [r[0] for r in rows] != list(range(1,19)):
        raise ValueError("Need all 18 committed LoRA epochs")
    scores = [json.loads(r[4]) for r in rows]
    for r,s in zip(rows,scores,strict=True):
        if (s["step"] != 1000*r[0] or not math.isfinite(s["chrf"])
                or not math.isfinite(s["val_loss"])
                or {k:v["count"] for k,v in s["domains"].items()} != VAL
                or not math.isclose(s["chrf"],sum(v["chrf"] for v in s["domains"].values())/2,
                                    rel_tol=0.,abs_tol=1e-10)):
            raise ValueError(f"Invalid validation record for epoch {r[0]}")
    return rows[17] if scores[17]["chrf"] > max(s["chrf"] for s in scores[:17]) else rows[14]


def finished():
    with closing(sqlite3.connect((FULL/"control.sqlite").as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        if db.execute("SELECT 1 FROM inflight").fetchone():
            raise ValueError("LoRA is still in progress")
        rows = db.execute("SELECT epoch,signature,filename,sha256,metrics FROM epochs ORDER BY epoch").fetchall()
    choose(rows)
    return rows


def bundle(row):
    _, _, name, sha, _ = row
    if Path(name).name != name or not name.endswith(".bundle"):
        raise ValueError("Unexpected LoRA checkpoint filename")
    local = BASE/name
    path = local if local.exists() else FULL/name
    if path.resolve().parent != path.parent.resolve() or digest(path) != sha:
        raise ValueError("LoRA candidate digest mismatch")
    return path


def verify_candidate(row, settings):
    import torch
    from storage_paths import SELECTION
    from train_full import config_hash
    from train_pilot import translation_scores
    from translation_checks import repeated

    epoch, signature, filename, sha, raw = row
    metrics = json.loads(raw)
    state = torch.load(bundle(row), map_location="cpu", mmap=True, weights_only=True)
    spec = state["spec"]
    if (epoch_signature(epoch, settings["signature"], settings["spec"].get("parent")) != signature
            or config_hash(spec) != signature or state["step"] != metrics["step"]
            or spec["validation"] != VAL or spec["settings"]["mtp_mode"] != "off"):
        raise ValueError("Changed validation settings, ancestry or step")
    manifest = SELECTION/"sentences_val.jsonl"
    if digest(manifest) != spec["files"][manifest.name]:
        raise ValueError("Changed validation data")
    rows = [json.loads(line) for line in manifest.read_bytes().splitlines()]
    docs = validate_predictions(state["predictions"], rows, VAL)
    pairs = defaultdict(list)
    for i, sample in enumerate(rows):
        if sample.get("split","val") != "val":
            raise ValueError("Only validation predictions are allowed")
        pairs[sample["dataset"]].append((docs[i]["text"],sample["text"].strip()))
    measured = translation_scores(pairs)
    for key in ("chrf","bleu"):
        if (not math.isclose(measured[key],metrics[key],abs_tol=1e-8)
                or any(not math.isclose(measured["domains"][k][key],metrics["domains"][k][key],
                                        abs_tol=1e-8) for k in VAL)):
            raise ValueError(f"Epoch {epoch} failed independent {key} check")
    capped = sum(p["tokens"] == spec["settings"]["max_new_tokens"] for p in docs.values())
    if capped != metrics["hit_generation_limit"]:
        raise ValueError("Validation generation cap count changed")
    return dict(epoch=epoch,signature=signature,checkpoint=filename,sha256=sha,step=state["step"],
                **measured,val_loss=metrics["val_loss"],capped=capped,
                repeated=sum(repeated(p["text"]) for p in docs.values()),
                grounding_panel=metrics["grounding_panel"],revision=spec["revision"],
                features=spec["features"],validation_features=spec["validation_features"],
                source_hashes=spec["files"],ancestry=spec.get("parent"),
                interface={k:hashlib.sha256(v).hexdigest() for k,v in state["interface"].items()},
                modules={k:list(v.shape) for k,v in state["modules"].items()})


def attach_reports(candidate):
    key = Path(candidate["checkpoint"]).with_suffix(".json").name
    for label,folder in (("bleurt",OUTPUT),("translations",OUTPUT.parent/"translation_checks")):
        report = json.loads((folder/key).read_bytes())
        if any(report[k] != candidate[k] for k in ("epoch","signature","checkpoint","sha256")):
            raise ValueError("Report belongs to a different checkpoint")
        if label == "bleurt":
            scores = report["scores"]
            if (report["metric"] != "BLEURT-20" or report["count"] != sum(VAL.values())
                    or len(scores["items"]) != sum(VAL.values())
                    or not all(math.isfinite(x) for x in scores["items"].values())
                    or not math.isclose(scores["mean"],sum(scores[k] for k in VAL)/2)):
                raise ValueError("Invalid semantic report")
            candidate["bleurt"] = scores["mean"]
        elif any(report["overall"][k] != candidate[k] for k in ("repeated","capped")):
            raise ValueError("Inconsistent repetition or truncation count")
        publish(BASE/f"{label}-{key}",report)


def finalize():
    import os
    from train_full import config_hash

    rows = finished()
    winner = choose(rows)
    settings = json.loads((FULL/"settings.json").read_bytes())
    if config_hash(settings["spec"]) != settings["signature"]:
        raise ValueError("Changed LoRA settings")
    BASE.mkdir(exist_ok=True)
    reports = {n:verify_candidate(rows[n-1],settings) for n in (15,18)}
    selected = reports[winner[0]]
    manifest = BASE/"manifest.json"
    if manifest.exists() and json.loads(manifest.read_bytes())["sha256"] != selected["sha256"]:
        raise ValueError("Refusing to replace a different finalized parent")
    for report in reports.values():
        attach_reports(report)
    path = bundle(winner)
    dest = BASE/path.name
    if path != dest:
        temp = dest.with_suffix(".copying")
        with path.open("rb") as src, temp.open("wb") as out:
            shutil.copyfileobj(src,out,2**20)
            out.flush()
            os.fsync(out.fileno())
        if digest(temp) != selected["sha256"]:
            raise ValueError("Incomplete V2 Base copy")
        commit_file(temp,dest)
    if digest(dest) != winner[3] or finished() != rows:
        raise ValueError("Parent or journal changed during verification")
    history = {str(r[0]):json.loads(r[4])["chrf"] for r in rows}
    comparison = dict(chrf=history, best_epoch=int(max(history,key=history.get)),
                      delta18_vs15=history["18"]-history["15"],
                      delta18_vs1=history["18"]-history["1"],
                      selected_vs1=selected["chrf"]-history["1"], selected=winner[0], rule=RULE)
    publish(BASE/"comparison.json",dict(comparison,candidates=reports))
    publish(manifest,dict(selected,version=1,finalized=True,selection=comparison))
    print(json.dumps(comparison,indent=2))


if __name__ == "__main__":
    with FileLock(RUN/"train.lock",timeout=0), FileLock(RUN/"cache.lock",timeout=0):
        finalize()
