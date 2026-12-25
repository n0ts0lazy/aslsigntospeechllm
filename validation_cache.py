import hashlib
import itertools
import json
import os
from pathlib import Path
import time

from filelock import FileLock
from control import RUN
from storage_paths import FEATURES, SELECTION, VALIDATION_FEATURES, TEST_FEATURES

FOLDER = RUN / "cache"
PLAN = FOLDER / "validation.json"
TEST_PLAN = FOLDER / "test.json"
TASKS = ("sentences", "words")
KEYS = tuple("val-" + task for task in TASKS)


def write_json(path, value):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2), encoding="utf8")
    for attempt in range(10):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.05)


def read_plan(folder=FOLDER, *, test=False):
    path = folder / (TEST_PLAN if test else PLAN).name
    return json.loads(path.read_bytes()) if path.is_file() else None


def validation_spec(training, selection=SELECTION, *, test=False):
    """Bind both held-out manifests to the exact frozen encoder and training cache."""
    split = "test" if test else "val"
    h = hashlib.sha256(f"s2s-bf16-{split}-v1\0".encode() + training.name.encode())
    counts = {}
    for task in TASKS:
        path = selection / f"{task}_{split}.jsonl"
        data = path.read_bytes()
        h.update(task.encode() + hashlib.sha256(data).digest())
        counts[split + "-" + task] = len(data.splitlines())
        if not counts[split + "-" + task]:
            raise ValueError(f"Empty {split} manifest")
    return dict(training=str(training), signature=h.hexdigest(), counts=counts,
                destination=str(TEST_FEATURES if test else VALIDATION_FEATURES))


def output(plan):
    return Path(plan["destination"]) / plan["signature"]


def log_folder(plan, folder=FOLDER):
    return folder / ("test" if "test-words" in plan["counts"] else "validation") / plan["signature"]


def train_snapshot(folder=FOLDER):
    return json.loads((folder / "progress.json").read_bytes())


def verify_training(data, plan):
    if (data["total"] <= 0 or data["completed"] != data["total"]
            or Path(data["output"]) != Path(plan["training"])):
        raise RuntimeError("Training feature cache incomplete or changed")


def validated_folder(training, folder=FOLDER, selection=SELECTION, *, test=False):
    plan = read_plan(folder, test=test)
    if not plan or plan["spec"] != validation_spec(training, selection, test=test):
        raise RuntimeError("Missing or stale held-out cache plan")
    spec = plan["spec"]
    marker = log_folder(spec, folder) / "complete.json"
    if not marker.exists() or json.loads(marker.read_bytes()) != spec:
        raise RuntimeError("Held-out features have not finished")
    root = output(spec)
    for task in TASKS:
        n = spec["counts"][("test-" if test else "val-") + task]
        if any(not (root / task / f"{task}-{i:06}.safetensors").is_file() for i in range((n+31)//32)):
            raise RuntimeError(f"Missing {task} held-out shard")
    return root


def batches(block, selection=SELECTION, *, test=False):
    split = "test" if test else "val"
    for task in TASKS:
        with (selection / f"{task}_{split}.jsonl").open("rb") as src:
            # Pass only source routing fields into frozen feature extraction.
            fields = ("dataset","id","sha256","path","member","frames","split")
            rows = ((task, {k:r[k] for k in fields if k in r}) for r in map(json.loads, src))
            for i, items in enumerate(itertools.batched(rows, block)):
                yield task, i, items


def validation_worker_spec(training, *, test=False):
    job = read_plan(test=test)
    stage = "test" if test else "validation"
    if not job or job["stage"] != stage or job["spec"] != validation_spec(training, test=test):
        raise RuntimeError(f"{stage} worker configuration mismatch")
    verify_training(train_snapshot(), job["spec"])
    return job["spec"]


def finish(spec, counts):
    if dict(counts) != spec["counts"]:
        raise RuntimeError("Held-out counts do not match the selected manifests")
    write_json(log_folder(spec) / "complete.json", spec)


def prepare_split(test=False):
    data = train_snapshot()
    if Path(data["output"]).parent != FEATURES:
        raise RuntimeError("Unexpected training root")
    job = dict(spec=validation_spec(Path(data["output"]), test=test))
    training = Path(data["output"])
    verify_training(data, job["spec"])
    if test:
        validated_folder(training)
    stage = "test" if test else "validation"
    job["stage"] = stage
    write_json(TEST_PLAN if test else PLAN, job)
    print(f"Starting {stage} BF16 feature cache. Training disabled.", flush=True)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("training", "validation", "test"))
    split = parser.parse_args().split
    FOLDER.mkdir(parents=True, exist_ok=True)
    with FileLock(RUN / "cache.lock", timeout=0):
        from feature_cache import cli
        if split != "training":
            prepare_split(test=split == "test")
        cli([] if split == "training" else ["--" + split])
