"""Time the pilot's CPU cache reader. No model, optimization or validation reads."""
from collections import defaultdict
import json
import os
import random
from statistics import median
from time import perf_counter

import psutil
import torch

from control import RUN
from train_data import select, prefetch, read_clip
from train_pilot import Settings
from validation_cache import train_snapshot, verify_training, write_json


def measure(root, rows, workers):
    start = perf_counter()
    size = 0
    free = psutil.virtual_memory().available
    reader = prefetch(rows, lambda row: read_clip(root, row), workers, lambda: 40)
    for i, (expected, clip) in enumerate(zip(rows, reader, strict=True)):
        if expected != clip.row:
            raise ValueError("Reader reordered clips")
        size += clip.features.nbytes
        if i % 16 == 0:
            free = min(free, psutil.virtual_memory().available)
            if free < 22 * 2**30:
                raise MemoryError("Preserving desktop RAM reserve")
    elapsed = perf_counter() - start
    return dict(workers=workers, seconds=round(elapsed, 4), clips_s=round(len(rows)/elapsed, 2),
                sample_bytes=size, min_free_ram_gib=round(free/2**30, 2))


def run():
    if psutil.virtual_memory().available < 24 * 2**30:
        raise MemoryError("Insufficient spare RAM")
    import vision_features as vf
    torch.set_num_threads(1)
    root = vf.OUT / vf.signature()
    verify_training(train_snapshot(), {"training": str(root)})
    cfg = Settings()
    rows = select("train", cfg.seed)
    rng = random.Random(cfg.seed)
    rng.shuffle(rows)
    # Use the same random order and working set for each pass. This measures
    # CPU loading and tensor checks with a warm OS file cache, not SSD bandwidth.
    rows = rows[:256]
    warmup = measure(root, rows, cfg.readers)
    passes = []
    rates = defaultdict(list)
    for _ in range(3):
        order = [4, 8, 12, 16, 20]
        rng.shuffle(order)
        for workers in order:
            result = measure(root, rows, workers)
            if result["sample_bytes"] != warmup["sample_bytes"]:
                raise ValueError("Changed working set")
            passes.append(result)
            rates[workers].append(result["clips_s"])
    medians = {k: median(v) for k, v in sorted(rates.items())}
    report = dict(seed=cfg.seed, cache=root.name, sample_rows=len(rows), warmup=warmup,
                  warm_median_clips_s=medians, measurements=passes)
    folder = RUN / "preflight"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "readers.json", report)
    print(json.dumps(medians))


if __name__ == "__main__":
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    run()
