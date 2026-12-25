import hashlib
import json
import sqlite3
from pathlib import Path


from control import RUN
from epoch_bleurt import FULL

OUT = RUN / "evaluation" / "frames_epoch8"


def settings(folder=FULL):
    data = json.loads((folder / "settings.json").read_bytes())
    fingerprint = hashlib.sha256(json.dumps(data["spec"], sort_keys=True).encode()).hexdigest()
    if fingerprint != data["signature"] or data["spec"]["parent"]["epoch"] != 7:
        raise ValueError("Not the signed epoch 7 continuation")
    return data


def connect(folder=FULL):
    return sqlite3.connect((folder / "control.sqlite").as_uri() + "?mode=ro", uri=True, timeout=10)

def committed_epoch(db, signature):
    row = db.execute("SELECT signature,filename,sha256,metrics FROM epochs WHERE epoch=8").fetchone()
    if row is None:
        return None
    if row[0] != signature or Path(row[1]).name != row[1]:
        raise RuntimeError("Checkpoint belongs to another run")
    if db.execute("SELECT 1 FROM epochs WHERE epoch>8").fetchone() or db.execute(
            "SELECT 1 FROM inflight").fetchone():
        raise RuntimeError("Unexpected later epoch")
    scores = json.loads(row[3])
    if scores["step"] != 8000 or scores["train_clips"] != 16000 or {
            k: v["count"] for k, v in scores["domains"].items()} != {"how2sign": 1739, "openasl": 223}:
        raise ValueError("Incomplete epoch 8")
    return row[1], row[2], scores
