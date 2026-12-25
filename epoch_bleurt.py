"""CPU-only BLEURT-20 on committed validation translations. Never opens test data."""
import hashlib
import io
import json
import os
from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3
import subprocess
import sys
import time

from filelock import FileLock, Timeout

ROOT = Path(__file__).resolve().parent
FULL = ROOT / "runs/full"
OUTPUT = ROOT / "runs/evaluation/full_bleurt"


def commits(folder):
    # Release the read transaction before doing any checkpoint I/O or inference.
    uri = (folder / "control.sqlite").resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True, timeout=2)) as db:
        return db.execute(
            "SELECT epoch,signature,filename,sha256,metrics FROM epochs ORDER BY epoch"
        ).fetchall()


def epoch_signature(epoch, signature, parent):
    while parent and epoch <= parent["epoch"]:
        signature, parent = parent["signature"], parent.get("parent")
    return signature


def validate_predictions(predictions, manifest, counts):
    docs = {}
    for item in predictions:
        i = item["index"]
        if (type(i) is not int or i in docs or i < 0 or i >= len(manifest)
                or item["domain"] != manifest[i]["dataset"] or not isinstance(item["text"], str)):
            raise ValueError("Invalid validation prediction or source")
        docs[i] = item
    if len(docs) != len(manifest) or Counter(d["domain"] for d in docs.values()) != counts:
        raise ValueError("Incomplete validation predictions")
    return docs


def publish(path, report):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, allow_nan=False, indent=2), encoding="utf8")
    for attempt in range(6):
        try:
            tmp.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(.05)


def validation_inputs(row, folder=FULL):
    import torch
    from storage_paths import SELECTION

    epoch, signature, filename, sha, metrics = row
    if Path(filename).name != filename or not filename.endswith(".bundle"):
        raise ValueError("Invalid checkpoint name")
    settings = json.loads((folder / "settings.json").read_bytes())
    spec = settings["spec"]
    expected = epoch_signature(epoch, settings["signature"], spec.get("parent"))
    # Resolve implementation-only restarts, newest first, before earlier stages.
    for key, folder_name in (("pairing", "pairing12"),
                             ("loader", "loader64")):
        if key not in spec or epoch > spec["parent"]["epoch"]:
            continue
        saved = json.loads((folder / folder_name / "settings.json").read_bytes())
        if (saved["signature"] != spec["parent"]["signature"]
                or hashlib.sha256(json.dumps(saved["spec"], sort_keys=True).encode()).hexdigest()
                != saved["signature"]):
            raise ValueError(f"Unexpected {key} parent signature")
        settings, spec = saved, saved["spec"]
    if expected != settings["signature"]:
        if "word_loops" in spec and spec["parent"]["parent"]["epoch"] < epoch <= spec["parent"]["epoch"]:
            archive = "word_loops"
        else:
            archive = "foundation" if epoch <= 6 else "retry" if epoch == 7 else "alignment"
        path = folder / archive / "settings.json"
        original = json.loads(path.read_bytes())
        if original["signature"] != expected:
            raise ValueError("Unexpected ancestor signature")
        settings, spec = original, original["spec"]
    raw = (SELECTION / "sentences_val.jsonl").read_bytes()
    if (signature != settings["signature"]
            or hashlib.sha256(raw).hexdigest() != spec["files"]["sentences_val.jsonl"]):
        raise ValueError("Run or validation manifest changed")
    manifest = [json.loads(line) for line in raw.splitlines()]
    if any(item.get("split", "val") != "val" for item in manifest):
        raise ValueError("Non-validation row")
    # Read once and close promptly so the trainer can rotate old bundles on Windows.
    raw = (folder / filename).read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha:
        raise ValueError("Checkpoint digest mismatch")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    del raw
    if state["step"] != json.loads(metrics)["step"] or json.loads(json.dumps(state["spec"])) != spec:
        raise ValueError("Checkpoint configuration mismatch")
    docs = validate_predictions(state["predictions"], manifest, spec["validation"])
    return manifest, docs, spec["settings"]["max_new_tokens"]


def review_translations(row, folder=FULL):
    from train_data import select
    from translation_checks import summarize

    epoch, signature, filename, sha, _ = row
    manifest, docs, limit = validation_inputs(row, folder)
    refs = {i: item["text"].strip() for i, item in enumerate(manifest)}
    panel = [r.index for r in select("val", 42)]
    review = summarize(manifest, docs, limit, panel)
    review.update(epoch=epoch, signature=signature, checkpoint=filename, sha256=sha)
    destination = OUTPUT.parent / "translation_checks"
    destination.mkdir(parents=True, exist_ok=True)
    publish(destination / Path(filename).with_suffix(".json").name, review)
    return refs, docs, panel


def score(row):
    from eval_metrics import bleurt_scores

    epoch, signature, filename, sha, _ = row
    refs, docs, panel = review_translations(row)

    def progress(done, total):
        publish(OUTPUT / "activity.json", dict(checkpoint=filename, state="scoring",
                                               done=done, total=total))
        print(f"Epoch {epoch} | BLEURT pairs {done}/{total}", flush=True)

    scores = bleurt_scores(refs, {epoch: docs}, controls=set(panel), progress=progress)[epoch]
    matched = sum(scores["items"][i] for i in panel) / len(panel)
    report = dict(epoch=epoch, signature=signature, checkpoint=filename, sha256=sha,
                  count=len(refs), metric="BLEURT-20", scores=scores, matched_32=matched)
    publish(OUTPUT / Path(filename).with_suffix(".json").name, report)
    print(f"Epoch {epoch} | {len(refs)} validation clips | BLEURT {scores['mean']:.6f}"
          f" | matched 32 {matched:.6f}", flush=True)
    if (FULL / "grounding/parent.json").exists():
        try:
            from grounding_comparison import compare
            compare()
        except (OSError, ValueError, KeyError, sqlite3.Error) as exc:
            print(f"Comparison report skipped: {exc}", flush=True)


def pending():
    for row in commits(FULL):
        name = row[2]
        if Path(name).name != name or not name.endswith(".bundle"):
            raise ValueError("Invalid checkpoint name")
        path = OUTPUT / Path(name).with_suffix(".json").name
        if (FULL / name).is_file() and not path.exists():
            yield row


def follow():
    """Wait without loading PyTorch. Release scorer RAM between validated epochs."""
    with FileLock(OUTPUT / "observer.lock", timeout=0):
        while True:
            try:
                with FileLock(str(FULL) + ".lock", timeout=0):
                    active = False
            except Timeout:
                active = True
            try:
                if any(pending()):
                    result = subprocess.run([sys.executable, "-B", "-u", "-X", "utf8", __file__],
                                            cwd=ROOT, check=False)
                    if result.returncode and active:
                        time.sleep(120)
            except sqlite3.OperationalError as exc:
                print(exc, flush=True)
            if not active:
                break
            time.sleep(15)


def start_observer():
    """One background observer per full run, independent of the foreground viewer."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "score.log").open("ab") as log:
        subprocess.Popen(
            [sys.executable, "-B", "-u", "-X", "utf8", __file__, "--follow"],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=(getattr(subprocess, "CREATE_NO_WINDOW", 0)
                           | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)),
        )


def main():
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    os.environ["HF_HOME"] = str(ROOT / ".cache/huggingface")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    try:
        if "--follow" in sys.argv:
            follow()
            return
        with FileLock(OUTPUT / "scorer.lock", timeout=0):
            for row in pending():
                try:
                    score(row)
                except Exception:
                    publish(OUTPUT / "activity.json", dict(checkpoint=row[2], state="failed"))
                    raise
    except Timeout:
        pass  # Another viewer already started scoring.


if __name__ == "__main__":
    main()
