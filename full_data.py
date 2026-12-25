"""Full training curriculum. Never open diagnostic or test rows."""

import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import orjson

from storage_paths import SELECTION
from train_data import (
    TASKS,
    Row,
    classifier,
    prefetch,
    read_validation_clip,
    target_for,
)

COUNTS = {
    "asl-alphabet": 87000,
    "asl-citizen": 40154,
    "wlasl": 11938,
    "ms-asl": 892,
    "how2sign": 31046,
    "openasl": 69693,
}
VAL = {"how2sign": 1739, "openasl": 223}
SCHEDULE = (
    ("Foundation", 6, (10, 25, 10, 2, 30, 23)),
    ("Translation", 8, (3, 12, 5, 1, 34, 45)),
    ("Refinement", 4, (1, 5, 3, 1, 35, 55)),
)


@dataclass(frozen=True)
class Plan:
    draws: int = 16000
    patience: int = 5
    seed: int = 42

    @property
    def epochs(self):
        return sum(n for _, n, _ in SCHEDULE)

    def phase(self, epoch):
        if not 1 <= epoch <= self.epochs:
            raise ValueError("Invalid epoch")
        for stage, n, weights in SCHEDULE:
            if epoch <= n:
                if self.draws % 100 or self.draws <= 0 or sum(weights) != 100:
                    raise ValueError("Invalid draw budget or weighting")
                return stage, {
                    k: w * self.draws // 100 for k, w in zip(COUNTS, weights, strict=True)
                }
            epoch -= n
        raise RuntimeError("Unknown stage")


def population(selection=SELECTION):
    mapping = classifier(selection)
    pools = defaultdict(list)
    validation = []
    sources, hashes = set(), set()
    for split, tasks in (("val", ("sentences", "words")), ("train", TASKS)):
        for task in tasks:
            with (selection / f"{task}_{split}.jsonl").open("rb") as stream:
                for index, line in enumerate(stream):
                    item = orjson.loads(line)
                    if item.get("split", split) != split:
                        raise ValueError("Manifest split mismatch")
                    if split == "val":
                        sources.add(item["source"])
                        hashes.add(item["sha256"])
                        if task == "words":
                            continue
                    elif item["source"] in sources or item["sha256"] in hashes:
                        raise ValueError("Validation leakage")
                    target = target_for(task, item, mapping)
                    if not target:
                        raise ValueError("Empty target")
                    row = Row(task, split, index, item, target)
                    if split == "train":
                        pools[row.source].append(row)
                    else:
                        validation.append(row)
    if {k: len(v) for k, v in pools.items()} != COUNTS or Counter(
        r.source for r in validation
    ) != VAL:
        raise ValueError("Selection no longer matches the frozen population")
    # Shuffle the reporting order once so early scores cover both validation domains.
    random.Random(42).shuffle(validation)
    return dict(pools), validation


def draw_cycle(pool, start, count, seed, source):
    """Index by absolute draw number so recovery never skips a partly used pool."""
    rows = []
    if not pool or start < 0 or count < 0:
        raise ValueError("Invalid curriculum pool")
    while count:
        cycle, offset = divmod(start, len(pool))
        order = list(pool)
        random.Random(f"{seed}:{source}:{cycle}").shuffle(order)
        size = min(count, len(order) - offset)
        rows.extend(order[offset : offset + size])
        count -= size
        start += size
    return rows


class Curriculum:
    """Replay validated scores to recover the active phase and actual draw offsets."""

    def __init__(self, plan):
        self.plan = plan
        self.slots = list(range(1, plan.epochs + 1))
        self.done = 0
        self.best = None
        self.stale = 0

    @property
    def timeline(self):
        return [self.plan.phase(slot)[0] for slot in self.slots]

    @property
    def complete(self):
        return self.done == len(self.slots)

    def record(self, epoch, stage, chrf):
        if self.complete or epoch != self.done + 1 or self.timeline[self.done] != stage:
            raise ValueError("Epoch does not match the recovered curriculum")
        if self.best is None or chrf > self.best:
            self.best, self.stale = chrf, 0
        else:
            self.stale += 1
        result = dict(phase_best=self.best, stale=self.stale)
        self.done += 1
        if self.stale >= self.plan.patience:
            # Drop only unused slots in this phase. No synthetic optimizer steps.
            while not self.complete and self.timeline[self.done] == stage:
                del self.slots[self.done]
        if not self.complete and self.timeline[self.done] != stage:
            self.best, self.stale = None, 0
        return result


def sample(pools, plan, epoch, *, slots=None):
    if slots is None:
        slots = range(1, plan.epochs + 1)
    if not 1 <= epoch <= len(slots):
        raise ValueError("Invalid curriculum epoch")
    stage, quotas = plan.phase(slots[epoch - 1])
    previous = Counter()
    for n in slots[:epoch - 1]:
        previous.update(plan.phase(n)[1])
    rows = []
    exposure = {}
    for source, amount in quotas.items():
        chosen = draw_cycle(pools[source], previous[source], amount, plan.seed, source)
        unique = len({r.index for r in chosen})
        exposure[source] = dict(
            draws=amount,
            unique=unique,
            repeats=amount - unique,
            cumulative_unique=min(COUNTS[source], previous[source] + amount),
        )
        rows.extend(chosen)
    if (
        len(rows) != plan.draws
        or Counter(r.source for r in rows) != quotas
        or any(r.split != "train" for r in rows)
    ):
        raise ValueError("Invalid epoch composition")
    # Pilot.train performs the joint shuffle using the saved sampler RNG.
    return stage, rows, exposure


class Validation:
    """Read in bounded order from E without loading all validation tensors into RAM."""

    def __init__(self, root, rows, readers, resources):
        if not rows or any(x.split != "val" or x.task != "sentences" for x in rows):
            raise ValueError("Expected validation sentences")
        self.root, self.rows, self.readers, self.resources = root, rows, readers, resources

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return self.from_index(0)

    def from_index(self, start):
        if not 0 <= start <= len(self.rows):
            raise ValueError("Invalid validation cursor")
        return prefetch(
            self.rows[start:],
            lambda row: read_validation_clip(self.root, row),
            self.readers,
            self.resources.depth,
        )
