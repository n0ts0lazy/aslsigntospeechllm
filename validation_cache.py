"""One cache queue. The handoff waits without loading Torch or acquiring any GPU memory."""
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys
import time

from filelock import FileLock, Timeout
from control import Journal, RUN, supervise
from storage_paths import FEATURES, SELECTION

FOLDER = RUN / "cache"
PLAN = FOLDER / "validation.json"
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


def read_plan(folder=FOLDER):
    path = folder / PLAN.name
    return json.loads(path.read_bytes()) if path.is_file() else None


def validation_spec(training, selection=SELECTION):
    """Bind both held-out manifests to the exact frozen encoder and training cache."""
    h = hashlib.sha256(b"s2s-bf16-val-v1\0" + training.name.encode())
    counts = {}
    for task in TASKS:
        path = selection / f"{task}_val.jsonl"
        data = path.read_bytes()
        h.update(task.encode() + hashlib.sha256(data).digest())
        counts["val-" + task] = len(data.splitlines())
        if not counts["val-" + task]:
            raise ValueError("Empty validation manifest")
    return dict(training=str(training), signature=h.hexdigest(), counts=counts)


def output(plan):
    return Path(plan["training"]).parent / "validation" / plan["signature"]


def log_folder(plan, folder=FOLDER):
    return folder / "validation" / plan["signature"]


def train_snapshot(folder=FOLDER):
    return json.loads((folder / "progress.json").read_bytes())


def verify_training(data, plan):
    if (data["total"] <= 0 or data["completed"] != data["total"]
            or Path(data["output"]) != Path(plan["training"])):
        raise RuntimeError("Training feature cache incomplete or changed")


def validated_folder(training, folder=FOLDER, selection=SELECTION):
    plan = read_plan(folder)
    if not plan or plan["spec"] != validation_spec(training, selection):
        raise RuntimeError("Missing or stale validation queue")
    spec = plan["spec"]
    marker = log_folder(spec, folder) / "complete.json"
    if not marker.exists() or json.loads(marker.read_bytes()) != spec:
        raise RuntimeError("Validation features have not finished")
    root = output(spec)
    for task in TASKS:
        n = spec["counts"]["val-" + task]
        if any(not (root / task / f"{task}-{i:06}.safetensors").is_file() for i in range((n+31)//32)):
            raise RuntimeError(f"Missing {task} validation shard")
    return root


def batches(block, selection=SELECTION):
    for task in TASKS:
        with (selection / f"{task}_val.jsonl").open("rb") as src:
            rows = ((task, json.loads(line)) for line in src)
            for i, items in enumerate(itertools.batched(rows, block)):
                yield task, i, items


def validation_worker_spec(training):
    job = read_plan()
    if not job or job["stage"] != "validation" or job["spec"] != validation_spec(training):
        raise RuntimeError("Validation worker configuration mismatch")
    verify_training(train_snapshot(), job["spec"])
    return job["spec"]


def finish(spec, counts):
    if dict(counts) != spec["counts"]:
        raise RuntimeError("Validation counts do not match the selected manifests")
    write_json(log_folder(spec) / "complete.json", spec)


def launch_validation(job, interactive):
    if job["spec"] != validation_spec(Path(job["spec"]["training"])):
        raise RuntimeError("Validation selection changed after queueing")
    verify_training(train_snapshot(), job["spec"])
    job["stage"] = "validation"
    write_json(PLAN, job)
    print("Starting held-out BF16 feature cache. Training disabled.", flush=True)
    supervise(FOLDER, [sys.executable, "-B", "-u", "-X", "utf8", "feature_cache.py", "--validation"],
              interactive=interactive)


def wait_for_cache(interactive=False):
    """Use both the supervisor exit event and lock release. Never advance on stop or error."""
    lock = FileLock(FOLDER / "handoff.lock", timeout=0)
    try:
        lock.acquire()
    except Timeout:
        return  # Another listener already owns this queue.
    try:
        journal = Journal(FOLDER)
        try:
            print(f"Waiting for cache completion | PID {os.getpid()}", flush=True)
            while True:
                try:
                    with FileLock(str(FOLDER) + ".lock", timeout=0):
                        last = journal.db.execute(
                            "SELECT event,detail FROM log WHERE event!='request' ORDER BY id DESC LIMIT 1"
                        ).fetchone()
                    break
                except Timeout:
                    time.sleep(3)
            if last != ("complete", "0"):
                print(f"Cache ended with {last}. Validation remains pending until resume.", flush=True)
                return
        finally:
            journal.db.close()
        job = read_plan()
        if job and job["stage"] == "queued":
            launch_validation(job, interactive)
    finally:
        lock.release()


def queue():
    data = train_snapshot()
    training = Path(data["output"])
    if training.parent != FEATURES:
        raise RuntimeError("Unexpected feature drive or cache directory")
    job = dict(stage="queued", spec=validation_spec(training))
    if PLAN.exists() and read_plan() != job:
        raise RuntimeError("Different queue already registered")
    write_json(PLAN, job)
    print(json.dumps(job), flush=True)
    wait_for_cache()


if __name__ == "__main__":
    if sys.argv[1:] != ["--queue"]:
        raise SystemExit("Use --queue to append the two validation manifests")
    queue()
