"""Training-only placement of frozen input rows and decoder activations."""

from collections import Counter

import torch
from torch import nn
from torch.nn import functional as F

from pilot_step import keep_activations
from train_vocab import SIZE

GIB = 2**30
ROW_WIDTH = 4096


class InputRows(nn.Module):
    """Compact IDs stay unchanged. Only this module sees physical cache slots.

    Called on the model stream, never from the loader. Cache contents are
    disposable. The host table remains the authoritative BF16 copy.
    """

    def __init__(self, host, device, capacity):
        super().__init__()
        w = host.weight
        if (w.requires_grad or w.device.type != "cpu" or w.dtype != torch.bfloat16
                or tuple(w.shape) != (SIZE, ROW_WIDTH) or not 0 < capacity < SIZE):
            raise ValueError("Expected a frozen compact BF16 host lookup")
        self.host = host
        self.device = device
        self.capacity = capacity
        self.register_buffer("weight", None, persistent=False)
        self.register_buffer("slots", None, persistent=False)
        self.begin_training()

    @torch.no_grad()
    def begin_training(self):
        # Do not switch on model.train()/eval(). Repetition probes toggle
        # those modes in the middle of an optimizer update.
        if self.slots is None:
            self.weight = None
            self.weight = torch.empty((self.capacity, ROW_WIDTH), device=self.device,
                                      dtype=torch.bfloat16)
            self.slots = torch.full((SIZE,), -1, device=self.device, dtype=torch.long)
        else:
            # Identical cold start on resume and after an in-process validation.
            self.slots.fill_(-1)
        self.used = self.host_fallbacks = 0
        self.calls = self.refills = self.rows_loaded = self.resets = 0

    @torch.no_grad()
    def begin_validation(self, resources):
        # Use ordinary GPU lookup for long autoregressive loops when there
        # is room. Drop the scratch table before allocating the full one.
        if resources.batch_free() * GIB < self.host.weight.nbytes:
            return "cached-bf16"
        self.slots = self.weight = None
        self.weight = self.host.weight.detach().to(self.device)
        return "cuda-bf16"

    def summary(self):
        return dict(lookups=self.calls, refills=self.refills, rows_loaded=self.rows_loaded,
                    cache_resets=self.resets, resident_rows=self.used, host_fallbacks=self.host_fallbacks)

    @torch.no_grad()
    def forward(self, ids):
        if self.slots is None:
            return F.embedding(ids, self.weight)
        self.calls += 1
        flat = ids.reshape(-1)
        slots = self.slots.index_select(0, flat)
        if flat.numel() and slots.amin().item() < 0:
            # One copy per distinct missing ID, even for repeated video pads.
            absent = flat[slots < 0].unique()
            if self.used + absent.numel() > self.capacity:
                absent = flat.unique()
                if absent.numel() > self.capacity:
                    self.host_fallbacks += 1
                    return self.host(ids.cpu()).to(self.device)
                self.slots.fill_(-1)
                self.used = 0
                self.resets += 1
            end = self.used + absent.numel()
            source = self.host.weight.index_select(0, absent.cpu())
            self.weight[self.used:end].copy_(source)
            self.slots.index_copy_(0, absent, torch.arange(self.used, end, device=self.device))
            self.used = end
            self.refills += 1
            self.rows_loaded += absent.numel()
            slots = self.slots.index_select(0, flat)
        return F.embedding(slots.view_as(ids), self.weight)


class Residency:
    """Choose a checkpoint boundary only between complete optimizer updates."""

    # Earlier paired 8 vs 16 block peak difference, plus estimated BF16
    # dropout inputs and masks at the longest observed pilot length.
    ADAPTER_GIB = 1053 * (4096 * 2 + 12288) * 3 / GIB
    PER_BLOCK = (12.232 - 10.825) / 8 + ADAPTER_GIB

    def __init__(self, maximum, adaptive, cache_rows):
        self.maximum = self.current = maximum
        self.adaptive = adaptive and maximum > 8
        saving = ((SIZE - cache_rows) * ROW_WIDTH * 2 - SIZE * 8) / GIB if cache_rows else 0
        self.estimate16 = 12.232 + 16 * self.ADAPTER_GIB - saving
        self.counts = Counter()

    def choose(self, model, resources):
        if self.adaptive:
            # Includes reusable allocator blocks. This never changes the
            # allocator limit or imposes a desktop reserve.
            budget = torch.cuda.memory_allocated() / GIB + resources.batch_free()
            choice = next((n for n in (16, 12) if n <= self.maximum and
                           self.estimate16 - (16 - n) * self.PER_BLOCK <= budget), 8)
            if choice != self.current:
                keep_activations(model, choice)
                self.current = choice
        self.counts[str(self.current)] += 1

    def observe(self, previous_peak):
        # Use only new training highs. Do not reset process-wide telemetry
        # or count a prior validation/initialization peak as a training sample.
        peak = torch.cuda.max_memory_allocated()
        if peak > previous_peak:
            self.estimate16 = max(self.estimate16, peak / GIB + (16 - self.current) * self.PER_BLOCK)
