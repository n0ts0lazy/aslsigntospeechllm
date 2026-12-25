"""Read and verify the committed pilot before an independent full launch."""

import csv
import hashlib
import json
import math
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing

import torch

from control import RUN
from download_qwen import REV
from epochs import digest
from train_data import pilot
from train_pilot import translation_scores
from validation_cache import write_json

PILOT = RUN / "train"
RESULT = PILOT / "pilot_review.json"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_bundle(folder=PILOT):
    """Never create a pilot database or assume progress.json is a checkpoint."""
    with closing(
        sqlite3.connect((folder / "control.sqlite").as_uri() + "?mode=ro", uri=True)
    ) as db:
        require(
            db.execute("SELECT COUNT(*) FROM inflight").fetchone()[0] == 0,
            "Pilot still in progress",
        )
        record = db.execute("SELECT * FROM epochs WHERE epoch=1").fetchone()
        require(record is not None, "No committed pilot epoch")
        _, signature, name, expected, encoded = record
    path = folder / name
    require(
        path.resolve().parent == folder.resolve() and path.is_file() and digest(path) == expected,
        "Pilot checkpoint digest mismatch",
    )
    return path, expected, signature, json.loads(encoded)


def check_predictions(predictions, rows, scores, baseline):
    indexed = {str(r.index): r for r in rows}
    require(len(predictions) == len(indexed) == len(rows) == 32, "Incomplete validation")
    require(
        {str(p["index"]) for p in predictions} == indexed.keys() == baseline["results"].keys(),
        "Different pilot and baseline IDs",
    )
    pairs = defaultdict(list)
    for p in predictions:
        row = indexed[str(p["index"])]
        require(p["domain"] == row.source and math.isfinite(p["loss"]), "Invalid validation output")
        pairs[row.source].append((p["text"], row.target))
    calculated = translation_scores(pairs)
    require(all(calculated[k] == scores[k] for k in calculated), "Validation replay mismatch")
    require(
        all(x["count"] == 16 and x["empty"] < 16 for x in scores["domains"].values()),
        "Incomplete or empty validation domain",
    )
    require(
        scores["hit_generation_limit"] == sum(p["tokens"] == 128 for p in predictions),
        "Generation limit mismatch",
    )


def comparison(baseline, review):
    before, after = baseline["scores"], review["metrics"]
    rows = []
    for name in ("chrf", "bleu", "val_loss"):
        rows.append((name, before[name], after[name]))
    for source in ("how2sign", "openasl"):
        for name in ("chrf", "bleu", "empty"):
            rows.append(
                (
                    f"{source}_{name}",
                    before["domains"][source][name],
                    after["domains"][source][name],
                )
            )
    rows.append(("hit_generation_limit", before["capped"], after["hit_generation_limit"]))
    with (PILOT / "pilot_vs_D.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["metric", "D_step_zero", "pilot_epoch_1", "pilot_minus_D"])
        for name, a, b in rows:
            writer.writerow([name, a, b, b - a])


def review():
    torch.set_num_threads(2)
    path, checksum, signature, scores = verified_bundle()
    tiny = json.loads((RUN / "preflight/tiny_fit.json").read_bytes())
    require(
        tiny["passed"]
        and tiny["reset"]
        and tiny["replay_matched"] == 16
        and scores["initial"] == tiny["initial"],
        "Tiny fit or initialization mismatch",
    )
    baseline_path = RUN / "evaluation/D_asl.json"
    manifest = json.loads((RUN / "evaluation/baseline_manifest.json").read_bytes())
    require(digest(baseline_path) == manifest["sha256"][baseline_path.name], "Baseline changed")
    baseline = json.loads(baseline_path.read_bytes())
    train, val = pilot(42)
    state = torch.load(path, map_location="cpu", weights_only=True)
    spec = state["spec"]
    require(
        hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() == signature,
        "Pilot signature mismatch",
    )
    require(
        spec["revision"] == REV == baseline["revision"]
        and spec["features"] == tiny["cache"]
        and spec["validation_features"] == baseline["spec"]["cache"]
        and spec["settings"]["mtp_mode"] == "off",
        "Pilot configuration mismatch",
    )
    require(
        scores["train_clips"] == len(train) == 1048
        and scores["step"] == state["step"] == state["scheduler"]["last_epoch"] == 66,
        "Training or scheduler did not finish",
    )
    for k in ("train_loss", "val_loss", "chrf", "bleu", "train_seconds", "val_seconds"):
        require(math.isfinite(scores[k]) and scores[k] >= 0, f"Invalid {k}")
    require(scores["train_seconds"] > 0 and scores["val_seconds"] > 0, "Invalid runtime")
    for name in ("manifest.json", "classifier.json"):
        require(
            hashlib.sha256(state["interface"][name]).hexdigest() == spec["files"][name],
            f"Bad {name} in checkpoint",
        )
    groups = Counter()
    for key, x in state["modules"].items():
        require(torch.isfinite(x).all().item(), "Invalid adapter weights")
        groups[key.split(".")[0]] += x.numel()
    require(groups.keys() == {"decoder", "spatial", "temporal"}, "Missing trained components")
    slots = state["optimizer"]["state"]
    require(len(slots) == len(state["modules"]), "Incomplete optimizer")
    for group in slots.values():
        require(
            group["step"].item() == state["step"]
            and all(torch.isfinite(group[k]).all().item() for k in ("exp_avg", "exp_avg_sq")),
            "Invalid optimizer state",
        )
    check_predictions(state["predictions"], val, scores, baseline)
    deltas = {
        name: scores[name] - baseline["scores"][name] for name in ("chrf", "bleu", "val_loss")
    }
    result = dict(
        passed=True,
        sha256=checksum,
        checkpoint=path.name,
        metrics=scores,
        groups=groups,
        seed=42,
        signature=signature,
        delta_vs_D=deltas,
        training_clips_s=len(train) / scores["train_seconds"],
        validation_clips_s=len(val) / scores["val_seconds"],
        distinct_outputs=len({r["text"] for r in state["predictions"]}),
    )
    require(result["distinct_outputs"] > 1, "Every generation was identical")
    comparison(baseline, result)
    write_json(PILOT / "validation_predictions.json", state["predictions"])
    write_json(RESULT, result)
    return result


if __name__ == "__main__":
    print(json.dumps(review(), indent=2))
