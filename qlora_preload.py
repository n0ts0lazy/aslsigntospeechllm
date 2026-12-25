"""Bounded, CPU-only assembly of the next QLoRA training window."""
from concurrent.futures import wait
from contextlib import closing
from dataclasses import dataclass, replace
from time import perf_counter

import torch

from train_data import PREFETCH_CLIPS, io_pool, prefetch
from train_pilot import timed_windows


def preload_stats():
    return dict(cpu_windows=0, cpu_ready=0, cpu_raw_s=0., cpu_build_s=0.,
                cpu_wait_s=0., cpu_max_wait_s=0.)


@dataclass
class Prepared:
    window: tuple
    ordered: tuple
    tensors: dict
    lengths: list
    seconds: float


@torch.no_grad()
def assemble(window, prompt, *, pin=True):
    """Build one native padded CPU batch. Keep the unsorted draw for alignment."""
    start = perf_counter()
    if not window or any(c.row.split != "train" or c.features.device.type != "cpu" for c in window):
        raise ValueError("Expected CPU training clips")
    # Only feature storage needs early pinning. The much smaller text tensors
    # are trimmed first and pinned by the existing one-microbatch uploader.
    if pin:
        window = tuple(replace(c, features=c.features.pin_memory()) for c in window)
    ordered = tuple(sorted(window, key=lambda c: len(c.features), reverse=True))
    tensors = prompt.batch(ordered)
    lengths = tensors["attention_mask"].sum(dim=1).tolist()
    return Prepared(window, ordered, tensors, lengths, perf_counter()-start)


class PreparedPrompt:
    """Supply the exact requested microbatch after the live VRAM decision."""
    def __init__(self, source, prepared):
        self.source, self.prepared, self.offset = source, prepared, 0

    def __getattr__(self, key):
        return getattr(self.source, key)

    def batch(self, clips, *, with_target=True):
        if not with_target:
            # Repetition probes must never see the prepared training answers.
            return self.source.batch(clips, with_target=False)
        data = self.prepared
        start, end = self.offset, self.offset + len(clips)
        if not clips or end > len(data.ordered) or any(
                clip is not data.ordered[start+i] for i, clip in enumerate(clips)):
            raise ValueError("Prepared batch and current training order disagree")
        seq = slice(start, end)
        width = max(data.lengths[seq])
        t = data.tensors
        result = {k: t[k][seq, :width].contiguous() for k in ("input_ids", "labels", "attention_mask")}
        result.update(position_ids=t["position_ids"][:, seq, :width].contiguous(),
                      features=t["features"][seq], grids=t["grids"][seq])
        if "history_dropout" in t:
            rates = t["history_dropout"][seq]
            # Omitting the key for a zero-rate group also preserves CUDA RNG use.
            if rates.any():
                result["history_dropout"] = rates
        self.offset = end
        return result


def _next_batch(source, prompt, pin):
    window, raw_wait = next(source)
    raw_done = perf_counter()
    return assemble(window, prompt, pin=pin), raw_wait, raw_done


def training_windows(rows, read, readers, size, depth, prompt, stats, *, pin=True):
    """Prepare one ordered batch ahead, without blocking on future reads."""
    if len(rows) % size:
        raise ValueError("Incomplete optimizer window")
    # A prepared window replaces part of the 64-clip raw lookahead budget.
    def raw_depth():
        return min(PREFETCH_CLIPS-size, depth()) if prompt is not None else depth()

    with closing(prefetch(rows, read, readers, raw_depth)) as raw:
        source = timed_windows(raw, size)
        if prompt is None:
            for window, raw_wait in source:
                yield window, raw_wait, None
            return

        with io_pool("QLoRA-assemble", 1) as pool:
            pending = None
            try:
                count = len(rows) // size
                for index in range(count):
                    if pending is None:
                        # The first next() opens prefetch and its worker-lifetime
                        # reader pool on the owning thread, before any handoff.
                        window, raw_wait = next(source)
                        prepared = None
                    else:
                        ready = pending.done()
                        started = perf_counter()
                        prepared, raw_elapsed, raw_done = pending.result()
                        delay = perf_counter() - started
                        pending = None
                        window = prepared.window
                        # Keep loader.csv limited to raw waits on the critical path.
                        raw_wait = min(raw_elapsed, max(0., raw_done-started))
                        stats["cpu_windows"] += 1
                        stats["cpu_ready"] += int(ready)
                        stats["cpu_raw_s"] += raw_elapsed
                        stats["cpu_build_s"] += prepared.seconds
                        stats["cpu_wait_s"] += delay
                        stats["cpu_max_wait_s"] = max(stats["cpu_max_wait_s"], delay)
                    # Exactly one thread may advance the ordered raw iterator
                    # at a time. Resolve or drain the future before reuse/close.
                    if index+1 < count and depth() >= size:
                        pending = pool.submit(_next_batch, source, prompt, pin)
                    yield window, raw_wait, prepared
                    del prepared, window
            finally:
                if pending is not None and not pending.cancel():
                    wait([pending])
