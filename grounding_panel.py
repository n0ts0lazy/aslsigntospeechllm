"""Secondary, fixed validation controls. Only the raw predictions drive selection."""
from collections import defaultdict
import math
import random
from statistics import mean

import torch
from sacrebleu.metrics import CHRF

from grounding import long_how, loop_at, rerank, starts_third
from train_data import read_validation_clip
from translation_checks import repeated


def paired_panel(rows, per_group=12):
    grouped = defaultdict(list)
    for row in rows:
        if row.task != "sentences" or row.split != "val":
            raise ValueError("Grounding panel requires validation sentences")
        if row.record["frames"] >= 32:
            grouped[row.source, row.record["source"]].append(row)
    bins = defaultdict(list)
    for group in grouped.values():
        for row in group:
            n = row.record["frames"]
            choices = [(abs(c.record["frames"]-n), c.index, c) for c in group
                       if c.record["sha256"] != row.record["sha256"]
                       and c.target.casefold() != row.target.casefold()
                       and abs(c.record["frames"]-n) <= .20*n]
            if choices:
                key = "how2sign_long" if long_how(row) else row.source
                bins[key].append((row.index, min(choices)[2]))
    selected = {}
    for key in ("how2sign_long", "how2sign", "openasl"):
        rng = random.Random("grounding-3:" + key)
        pairs = sorted(bins[key], key=lambda p:p[0])
        rng.shuffle(pairs)
        for i, other in pairs[:per_group]:
            selected[i] = key, other
    return selected


class ValidationPanel:
    def __init__(self, validation):
        self.root = validation.root
        self.pairs = paired_panel(validation.rows)
        self.rows = []
        self.metric = CHRF()

    @torch.no_grad()
    def observe(self, clip, model, inputs, labeled, tokens, text, loss, tokenizer):
        if clip.row.index not in self.pairs:
            return
        key, other = self.pairs[clip.row.index]
        donor = read_validation_clip(self.root, other)
        if donor.grid != clip.grid or len(clip.features) != 784:
            raise ValueError("Incompatible validation control")
        x = labeled["features"][0]
        reverse = x.reshape(16,49,-1).flip(0).reshape_as(x)
        wrong = donor.features.to(x)
        # Keep timestamps, prompt and target constant, changing only the video.
        wrong_loss = model(**dict(labeled, features=[wrong])).item()
        reverse_loss = model(**dict(labeled, features=[reverse])).item()
        if not all(math.isfinite(v) for v in (wrong_loss, reverse_loss)):
            raise FloatingPointError("Invalid video control")
        guarded = tokens
        if any(loop_at(tokens[:i], t) or starts_third(tokens[:i], t) for i, t in enumerate(tokens)):
            guarded = model.generate(**inputs, rerank=rerank)
        candidate = tokenizer.decode(guarded, skip_special_tokens=True)
        reference = clip.row.target
        self.rows.append(dict(index=clip.row.index, other=other.index, group=key,
                              wrong_gap=wrong_loss-loss, reverse_gap=reverse_loss-loss,
                              raw=text, guarded=candidate, raw_loop=repeated(text),
                              guarded_loop=repeated(candidate), raw_length=len(tokens),
                              guarded_length=len(guarded),
                              raw_chrf=self.metric.sentence_score(text,[reference]).score,
                              guarded_chrf=self.metric.sentence_score(candidate,[reference]).score))

    def summary(self):
        if {r["index"] for r in self.rows} != set(self.pairs):
            raise ValueError("Incomplete secondary validation")
        summary = {}
        for group in sorted({r["group"] for r in self.rows}):
            items = [r for r in self.rows if r["group"] == group]
            summary[group] = dict(n=len(items),
                correct_over_wrong=sum(r["wrong_gap"]>0 for r in items),
                correct_over_reverse=sum(r["reverse_gap"]>0 for r in items),
                raw_loops=sum(r["raw_loop"] for r in items),
                guarded_loops=sum(r["guarded_loop"] for r in items),
                mean_sentence_chrf_delta=mean(r["guarded_chrf"]-r["raw_chrf"] for r in items))
        return summary
