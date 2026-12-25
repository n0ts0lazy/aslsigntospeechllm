"""Freeze a source-diverse validation panel and verify both sampling rates on CPU."""
from collections import Counter
import hashlib
import io
import json
import time
import zipfile

import numpy as np
import psutil

from epochs import digest
from frame_checkpoint import OUT, settings
from storage_paths import DATA, FEATURES, SELECTION
from validation_cache import validated_folder, write_json

DOMAINS = ("how2sign", "openasl")
BANDS = ((64, 127), (128, 255), (256, None))
ARMS = (32, 64)
PER_CELL = 16
GIB = 2**30


def memory_check(extra=0):
    if psutil.virtual_memory().available < (20 + extra) * GIB:
        raise MemoryError("Frame evaluation needs more available host memory")


def manifest(spec):
    raw = (SELECTION / "sentences_val.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest() != spec["files"]["sentences_val.jsonl"]:
        raise ValueError("Validation manifest changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    if (any(row.get("split", "val") != "val" for row in rows)
            or Counter(r["dataset"] for r in rows) != spec["validation"]):
        raise ValueError("Unexpected validation population")
    return rows


def selection(rows, per_cell=PER_CELL):
    """Selection uses only source identity, duration and a deterministic ordering."""
    if any(r.get("split", "val") != "val" for r in rows):
        raise ValueError("Validation only")
    seen = set()
    cells = []
    for dataset in DOMAINS:
        for lo, hi in BANDS:
            indices = [i for i, row in enumerate(rows)
                       if row["dataset"] == dataset and row["frames"] >= lo
                       and (hi is None or row["frames"] <= hi)]
            indices.sort(key=lambda i: hashlib.sha256(("42|" + rows[i]["sha256"]).encode()).digest())
            cell = []
            for i in indices:
                row = rows[i]
                if row["source"] in seen:
                    continue
                seen.add(row["source"])
                cell.append(dict(index=i, domain=dataset, band=lo, frames=row["frames"],
                                 sha256=row["sha256"], first=ARMS[len(cell) % 2]))
                if len(cell) == per_cell:
                    break
            if len(cell) != per_cell:
                raise ValueError("Insufficient distinct validation sources")
            cells.append(cell)
    return [item for group in zip(*cells, strict=True) for item in group]


def sample_indices(times, count):
    times = np.asarray(times, dtype=np.float64)
    if (count not in ARMS or len(times) < count or times[0] != 0
            or not np.isfinite(times).all() or not (np.diff(times) > 0).all()):
        raise ValueError("Invalid presentation timeline")
    ids = [int(abs(times - p).argmin()) for p in np.linspace(0, times[-1], count)]
    if len(set(ids)) != count:
        raise ValueError("Sampling reused a frame")
    return ids


def decode_pair(record):
    import av
    from vision_features import fit

    if record.get("split", "val") != "val":
        raise ValueError("Refusing non-validation source")
    path = (DATA / record["path"]).resolve()
    if not path.is_relative_to(DATA.resolve()):
        raise ValueError("Unexpected source path")
    if record.get("member"):
        with zipfile.ZipFile(path) as archive:
            raw = archive.read(record["member"])
    else:
        raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != record["sha256"]:
        raise ValueError("Source digest mismatch")
    with av.open(io.BytesIO(raw)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        frames = list(container.decode(stream))
        if len(frames) != record["frames"] or any(f.is_corrupt for f in frames):
            raise ValueError("Unexpected source frame count or corrupt clip")
        times = np.array([f.time if f.time is not None else i / float(stream.average_rate or 25)
                          for i, f in enumerate(frames)])
        times -= times[0]
        indices = {n: sample_indices(times, n) for n in ARMS}
        pixels = {}
        for i in sorted(set(indices[32] + indices[64])):
            image = frames[i].reformat(format="yuv420p")
            pixels[i] = fit(image.to_ndarray(format="rgb24"))
    return {n: (np.stack([pixels[i] for i in ids]), ids, times[ids].tolist())
            for n, ids in indices.items()}


def frame_hashes(pair):
    return {str(n): hashlib.sha256(arr.tobytes() + json.dumps([ids, times]).encode()).hexdigest()
            for n, (arr, ids, times) in pair.items()}


def prepare():
    memory_check(7)
    import torch
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from train_vocab import VOCAB_DIR
    from train_data import Row, Clip, Prompt, BLOCK
    from vision_features import Qwen3VLVideoProcessor, DEST

    torch.set_num_threads(2)
    config = settings()
    spec = config["spec"]
    rows = manifest(spec)
    items = selection(rows)
    root = validated_folder(FEATURES / spec["features"])
    if root.name != spec["validation_features"]:
        raise ValueError("Validation cache changed")
    prompt = Prompt(AutoTokenizer.from_pretrained(VOCAB_DIR, local_files_only=True))
    processor = Qwen3VLVideoProcessor.from_pretrained(DEST, local_files_only=True)
    for j, item in enumerate(items, 1):
        memory_check(4)
        i = item["index"]
        rec = rows[i]
        row = Row("sentences", "val", i, rec, rec["text"].strip())
        pair = decode_pair(rec)
        with safe_open(root / "sentences" / row.shard, framework="pt", device="cpu") as f:
            saved = json.loads(f.metadata()["rows"])[i % BLOCK]
        if saved != ["sentences", row.source, rec["id"], rec["sha256"], [16, 14, 14],
                     pair[32][1], pair[32][2]]:
            raise ValueError(f"32-frame timeline drift on row {i}")
        for n, (frames, indices, times) in pair.items():
            pixels = torch.from_numpy(frames).permute(0, 3, 1, 2)
            processed = processor(videos=[pixels], do_sample_frames=False, do_resize=False,
                                  cap_pixels_per_frame=False, return_tensors="pt", device="cpu")
            grid = (n // 2, 14, 14)
            if processed.video_grid_thw.tolist() != [list(grid)]:
                raise ValueError("Unexpected processor output")
            # Check sequence geometry only. No fake feature is ever scored.
            meta = torch.empty((49 * n // 2, 4096), device="meta")
            clip = Clip(row, meta, grid, tuple(times))
            inputs = prompt.batch([clip], with_target=False)
            teacher = prompt.batch([clip])
            length = inputs["input_ids"].size(1)
            if ("labels" in inputs or not teacher["labels"][0, :length].eq(-100).all()
                    or not torch.equal(inputs["position_ids"], teacher["position_ids"][:, :, :length])):
                raise ValueError("Prompt or target leakage")
        item["sample_digests"] = frame_hashes(pair)
        if j % 6 == 0:
            print(f"Verified {j}/{len(items)} | 32 and 64 | source, timeline, grid, prompt", flush=True)
    panel = dict(signature=config["signature"], split="val", seed=42, epoch=8, size=224,
                 max_new_tokens=128, sampling="nearest_pts", items=items)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "panel.json"
    if path.exists() and json.loads(path.read_bytes()) != panel:
        raise RuntimeError("Existing benchmark panel differs")
    write_json(path, panel)
    (OUT / "panel.sha256").write_text(digest(path) + "\n", encoding="ascii")
    print("Frozen", path, digest(path))


if __name__ == "__main__":
    if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    prepare()
