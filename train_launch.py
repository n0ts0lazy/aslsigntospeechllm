import argparse
import json
import os
from pathlib import Path

from filelock import FileLock, Timeout

from control import RUN, MEMORY_EXIT

FOLDER = RUN / "train"
FULL = RUN / "full"


def active(folder):
    try:
        with FileLock(str(folder) + ".lock", timeout=0):
            return False
    except Timeout:
        return True


def completed_cache(expected=None, run=RUN, *, locked=False):
    """Never enqueue training behind an active or incomplete cache run."""
    path = run / "cache" / "progress.json"
    if not path.exists():
        raise RuntimeError("Missing cache progress")
    data = json.loads(path.read_text(encoding="utf8"))
    if data["completed"] != data["total"] or data["total"] <= 0 or (not locked and active(path.parent)):
        raise RuntimeError("Cache still active or incomplete. No pilot scheduled.")
    if expected is not None and Path(data["output"]) != expected:
        raise RuntimeError("Cache model, code or manifest signature has changed")
    return data

def run_with_recovery(worker):
    """Retry an actual allocation failure once with reduced memory use."""
    import sys
    import subprocess
    try:
        return worker()
    except SystemExit as error:
        if error.code != MEMORY_EXIT or os.getenv("S2S_RECOVER_LOW_MEMORY") == "1":
            raise
        # Reinitialize CUDA and the decoder in a clean interpreter.
    env = dict(os.environ, S2S_RECOVER_LOW_MEMORY="1")
    raise SystemExit(subprocess.call([sys.executable, "-B", "-u", "-X", "utf8", *sys.argv], env=env))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("pilot", "full"))
    stage = parser.parse_args().stage
    completed_cache()
    os.environ["HF_HUB_OFFLINE"] = "1"
    with FileLock(RUN / "train.lock", timeout=0), FileLock(RUN / "cache.lock", timeout=0):
        if stage == "pilot":
            if (FULL / "control.sqlite").exists():
                raise RuntimeError("Full training already initialized")
            from train_pilot import worker
        else:
            from train_full import worker
        worker()


if __name__ == "__main__":
    run_with_recovery(main)
