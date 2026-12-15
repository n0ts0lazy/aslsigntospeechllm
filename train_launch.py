"""Explicit launch and control for the one-epoch pilot, independent of cache commands."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from filelock import FileLock, Timeout

from control import COMMANDS, ROOT, RUN, supervise
from train_dashboard import dispatch, watch

FOLDER = RUN / "train"


def active(folder):
    try:
        with FileLock(str(folder) + ".lock", timeout=0):
            return False
    except Timeout:
        return True


def completed_cache(expected=None, run=RUN):
    """Never enqueue training behind an active, paused or incomplete cache run."""
    path = run / "cache" / "progress.json"
    if not path.exists():
        raise RuntimeError("Missing cache progress")
    data = json.loads(path.read_text(encoding="utf8"))
    if data["completed"] != data["total"] or data["total"] <= 0 or active(path.parent):
        raise RuntimeError("Cache still active or incomplete. No pilot scheduled.")
    if expected is not None and Path(data["output"]) != expected:
        raise RuntimeError("Cache model, code or manifest signature has changed")
    return data


def launch():
    if active(FOLDER):
        raise RuntimeError("Pilot supervisor already present. Use train-dashboard.")
    completed_cache()
    FOLDER.mkdir(parents=True, exist_ok=True)
    with (FOLDER / "console.log").open("ab") as log:
        child = subprocess.Popen(
            [sys.executable, "-B", "-u", "-X", "utf8", "train_launch.py", "_supervise"],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    for _ in range(100):
        if child.poll() is not None:
            raise RuntimeError("Pilot did not start. Check runs/train/console.log")
        if active(FOLDER):
            watch(FOLDER)
            return
        time.sleep(.1)
    raise RuntimeError("Supervisor status uncertain. Check runs/train/console.log before retrying.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["pilot", "view", "_supervise", "_worker", *sorted(COMMANDS)])
    action = parser.parse_args(argv).action
    if action in ("view", "status"):
        watch(FOLDER, once=action == "status")
    elif action == "pilot":
        launch()
    elif action == "_supervise":
        completed_cache()
        supervise(FOLDER, [sys.executable, "-B", "-u", "-X", "utf8", "train_launch.py", "_worker"],
                  interactive=False)
    elif action == "_worker":
        if "S2S_PARENT" not in os.environ:
            raise RuntimeError("No supervisor")
        completed_cache()
        os.environ["HF_HUB_OFFLINE"] = "1"
        from train_pilot import worker
        worker()
    elif action in ("resume", "retry") and not active(FOLDER):
        if not (FOLDER / "control.sqlite").exists():
            raise RuntimeError("No pilot to resume")
        launch()
    else:
        print(dispatch(FOLDER, action))


if __name__ == "__main__":
    main()
