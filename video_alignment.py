"""Training-only two-way contrastive scoring of the same answer against two videos."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import nullcontext
import csv
import math
import re

import torch
from torch.nn import functional as F

from control import now
from train_data import read_clip

POLICY = dict(weight=0.10, temperature=0.20, min_words=4, max_jaccard=0.25,
              frame_tolerance=0.20, frames=32, per_domain=1, objective="paired_mean_nll_v1")
DOMAINS = ("how2sign", "openasl")


def words(row):
    return frozenset(re.findall(r"\w+", row.target.casefold()))


def source(row):
    if row.split != "train" or row.task != "sentences" or row.source not in DOMAINS:
        raise ValueError("Contrastive lookup accepts training sentences only")
    return row.source, row.record["source"]


class Partners:
    """Index by source and length. Never change which positive clips are sampled."""
    def __init__(self, pools, policy):
        self.policy = policy
        self.groups = defaultdict(list)
        for domain in DOMAINS:
            for row in pools[domain]:
                key = source(row)
                if row.source != domain:
                    raise ValueError("Wrong source pool")
                if row.record["frames"] >= policy["frames"]:
                    self.groups[key].append((row.record["frames"], row.index, row))
        for group in self.groups.values():
            group.sort(key=lambda item: item[:2])

    def match(self, row):
        group = self.groups[source(row)]
        cfg = self.policy
        n = row.record["frames"]
        a = words(row)
        if n < cfg["frames"] or len(a) < cfg["min_words"]:
            return None
        radius = int(n * cfg["frame_tolerance"])
        lo = bisect_left(group, (n - radius,))
        hi = bisect_right(group, (n + radius, math.inf))
        for _, _, other in sorted(group[lo:hi], key=lambda entry: (abs(entry[0] - n), entry[1])):
            if (row.index == other.index or row.record["id"] == other.record["id"]
                    or row.record["sha256"] == other.record["sha256"]):
                continue
            b = words(other)
            if len(b) >= cfg["min_words"] and len(a & b) <= cfg["max_jaccard"] * len(a | b):
                return other
        return None

    def choose(self, rows):
        selected = {}
        counts = defaultdict(int)
        for row in rows:
            if row.split != "train":
                raise ValueError("Validation or test row in training window")
            if row.task != "sentences" or counts[row.source] >= self.policy["per_domain"]:
                continue
            other = self.match(row)
            if other is not None:
                selected[row.index] = other
                counts[row.source] += 1
        return selected


def paired_backward(model, batch, wrong_video, count, policy, token_weights=None):
    """Exact first-order gradient of CE + weight*T*softplus((CE+ - CE-)/T).

    Score the negative once without a graph, then backpropagate the two branches
    separately to keep only one graph in VRAM. Both see the same history and LoRA
    dropout masks. RNG advances by one ordinary forward. No negative labels enter
    the decoder. The scalar loss returned to the dashboard is still positive CE.
    """
    if not model.training or len(batch["features"]) != 1 or batch["features"][0].shape != wrong_video.shape:
        raise ValueError("Expected a single training pair with matching video grids")
    weight, temp = policy["weight"], policy["temperature"]
    if not (0 < weight < 1 and 0 < temp):
        raise ValueError("Invalid contrastive weight or temperature")
    device = wrong_video.device
    devices = [device.index] if device.type == "cuda" else []
    wrong = dict(batch, features=[wrong_video])

    def forward(data):
        ctx = torch.autocast("cuda", dtype=torch.bfloat16) if devices else nullcontext()
        with ctx:
            if token_weights is None:
                loss = contrast = model(**data)
            else:
                logits, targets = model.target_logits(**data)
                losses = F.cross_entropy(logits.float(), targets, reduction="none")
                if losses.shape != token_weights.shape or losses.numel() != count:
                    raise ValueError("Contrast weights do not match supervised tokens")
                loss = losses.mean()
                contrast = torch.dot(losses, token_weights)
        if not torch.isfinite(torch.stack([loss, contrast])).all():
            raise FloatingPointError("Nonfinite alignment score")
        return loss, contrast

    with torch.random.fork_rng(devices=devices), torch.no_grad():
        _, reference = forward(wrong)
    with torch.random.fork_rng(devices=devices):
        pos, positive_score = forward(batch)
        delta = (positive_score.detach() - reference) / temp
        scale = weight * delta.sigmoid()
        penalty = weight * temp * F.softplus(delta)
        ((pos + scale * positive_score) * count).backward()
        pos = pos.detach()
        positive_score = positive_score.detach()
    _, neg = forward(wrong)
    (-scale * count * neg).backward()
    replay_error = (neg.detach() - reference).abs().item()
    return pos, (positive_score.item(), reference.item(), penalty.item(), count, replay_error)


class Alignment:
    def __init__(self, partners, cache, folder, epoch, attempt):
        self.partners = partners
        self.cache = cache
        self.path = folder / "alignment.csv"
        self.epoch, self.attempt = epoch, attempt
        self.total = 0
        self.wins = 0
        self.gap = self.cost = 0.
        self.worst_replay = 0.
        self.domains = dict.fromkeys(DOMAINS, 0)

    def prepare(self, window):
        window = tuple(window)
        self.selected = self.partners.choose(clip.row for clip in window)
        # The sampler may draw the same row on both sides of a shuffle boundary.
        # Each read creates a distinct Clip, even when the Row is shared. Keep
        # both draws for translation, but pair only the first selected occurrence.
        self.anchors = {}
        for clip in window:
            if clip.row.task == "sentences" and clip.row.index in self.selected:
                self.anchors.setdefault(clip.row.index, clip)
        self.stats = []

    def negative(self, group):
        # Called in the existing one-batch lookahead thread. A 32-frame clip
        # has 784 visual tokens and always occupies its own microbatch.
        matches = [c for c in group if self.anchors.get(c.row.index) is c]
        if not matches:
            return None
        if len(group) != 1:
            raise ValueError("Alignment requires a singleton video microbatch")
        clip = matches[0]
        row = self.selected[clip.row.index]
        other = read_clip(self.cache, row)
        if source(clip.row) != source(row) or clip.grid != other.grid or clip.grid != (16, 14, 14):
            raise ValueError("Incompatible 32-frame contrastive pair")
        return other.features

    def backward(self, model, batch, wrong, count):
        ce, stats = paired_backward(model, batch, wrong, count, self.partners.policy)
        self.stats.append(stats)
        return ce

    def record(self, step, tokens, loss):
        n = len(self.stats)
        if n != len(self.selected):
            raise RuntimeError(f"Contrastive pair count mismatch at step {step}: "
                               f"selected {len(self.selected)}, processed {n}")
        domains = dict.fromkeys(DOMAINS, 0)
        for row in self.selected.values():
            domains[row.source] += 1
            self.domains[row.source] += 1
        wins = sum(p < q for p, q, *_ in self.stats)
        gap = sum(q - p for p, q, *_ in self.stats)
        added = sum(v * k for _, _, v, k, _ in self.stats) / tokens
        replay = max((r[-1] for r in self.stats), default=0.)
        self.total += n
        self.wins += wins
        self.gap += gap
        self.cost += added * tokens
        self.worst_replay = max(self.worst_replay, replay)
        row = dict(timestamp=now(), epoch=self.epoch, attempt=self.attempt, step=step,
                   pairs=n, **domains, wins=wins, mean_gap=gap / n if n else None,
                   translation_loss=loss, added_loss=added, objective=loss + added + getattr(self, "ul", 0.) / tokens,
                   max_replay_error=replay)
        with self.path.open("a", newline="", encoding="utf8") as out:
            writer = csv.DictWriter(out, list(row))
            if out.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        if step % 1000 == 1:
            print(f"Alignment step {step} | pairs {n} | translation {loss:.5f} | "
                  f"added {added:.6f} | replay error {replay:.3g}", flush=True)

    def summary(self, tokens):
        if not all(self.domains.values()):
            raise RuntimeError("Missing alignment coverage")
        return dict(pairs=self.total, domains=self.domains, wins=self.wins,
                    mean_gap=self.gap / self.total, added_loss=self.cost / tokens,
                    max_replay_error=self.worst_replay)
