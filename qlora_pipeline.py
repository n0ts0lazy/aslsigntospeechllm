"""Limit alignment, negatives and device uploads to the active update."""
from concurrent.futures import wait
from contextlib import contextmanager
from functools import lru_cache
from itertools import chain
from time import perf_counter

import torch

from qlora_preload import PreparedPrompt
from qlora_targets import TargetAlignment
from train_data import io_pool
from train_pilot import microbatches


class VisualPrefixes:
    """Cache only exact rendered visual prompts, never labels or clip tensors."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

        @lru_cache(maxsize=256)
        def prefix(text):
            return tuple(tokenizer.encode(text, add_special_tokens=False))

        self.prefix = prefix

    def __call__(self, *args, **kwargs):
        return self.tokenizer(*args, **kwargs)

    def __getattr__(self, key):
        return getattr(self.tokenizer, key)

    def encode(self, text, *args, **kwargs):
        if (not args and kwargs == {"add_special_tokens": False} and isinstance(text, str)
                and "<|vision_start|>" in text and "<|vision_end|>" in text):
            return list(self.prefix(text))
        return self.tokenizer.encode(text, *args, **kwargs)


class Alignment(TargetAlignment):
    pending = None

    def negative(self, group):
        if self.pending and len(group) == 1:
            task = self.pending.get(id(group[0]))
            if task is not None:
                return task.result()
        return super().negative(group)

    def fetch(self, pool):
        # Only the selected first occurrence is a contrastive anchor, even
        # when a draw crosses a dataset shuffle boundary.
        for clip in self.anchors.values():
            self.pending[id(clip)] = pool.submit(super().negative, [clip])


class FirstPrompt:
    def __init__(self, prompt, first, task):
        self.source, self.first, self.task = prompt, first, task

    def __getattr__(self, name):
        return getattr(self.source, name)

    def batch(self, clips, *, with_target=True):
        if self.first is clips and with_target:
            self.first = None
            task, self.task = self.task, None
            return task.result()
        return self.source.batch(clips, with_target=with_target)


@contextmanager
def window_pipeline(run, window, maximum, overlap, prepared=None):
    groups = microbatches(window, maximum, run.resources.batch_free, first=run.step == 0)
    align = run.alignment
    if not overlap:
        if prepared is not None:
            raise ValueError("Prepared data requires the full-mode pipeline")
        align.prepare(window)
        yield groups, run.prompt
        return
    # Match pilot_preload's executor. The first prompt is queued before the
    # upload task that consumes it, so tokenizer calls never overlap.
    with io_pool("ASL-upload", 1) as uploads, io_pool("ASL-read", run.cfg.readers) as reads:
        tasks = []
        if prepared is not None:
            if prepared.window is not window:
                raise ValueError("Prepared data belongs to a different draw")
            prompt = PreparedPrompt(run.prompt, prepared)
        else:
            first = next(groups)
            ready = uploads.submit(torch.no_grad()(run.prompt.batch), first)
            tasks.append(ready)
            prompt = FirstPrompt(run.prompt, first, ready)
            groups = chain((first,), groups)
        align.pending = {}
        try:
            align.prepare(window)
            align.fetch(reads)
            yield groups, prompt
            if prepared is not None and prompt.offset != len(window):
                raise ValueError("Prepared optimizer window was not fully consumed")
        except BaseException:
            # On exceptions a traceback may retain the lookahead generator.
            # A FIFO fence drains any upload still referring to this window.
            uploads.submit(_fence).result()
            raise
        finally:
            tasks.extend(align.pending.values())
            for task in tasks:
                task.cancel()
            running = [t for t in tasks if not t.done()]
            if running:
                wait(running)
            align.pending = None


def _fence():
    pass


class InputWait:
    """Measure caller stalls, not CUDA event wait time or display rate."""
    def __init__(self):
        self.elapsed = self.first = 0.
        self.count = 0
        self.start = perf_counter()

    def __call__(self, point):
        if point == "input":
            self.start = perf_counter()
        elif point == "forward":
            delta = perf_counter() - self.start
            if not self.count:
                self.first = delta
            self.count += 1
            self.elapsed += delta
