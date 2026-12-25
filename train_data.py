"""Deterministic pilot selection, feature reads and Qwen3.5 multimodal batches."""
from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from types import SimpleNamespace

import orjson
import torch
from safetensors import safe_open

from download_qwen import REV
from storage_paths import SELECTION

BLOCK = 32
PREFETCH_CLIPS = 64
_worker_pools = ContextVar("worker_pools", default=None)
TASKS = ("sentences", "words", "alphabet")
PROMPTS = {
    "sentences": "Translate this American Sign Language video into English. Return only the translation.",
    "words": "Identify this isolated ASL sign. Return only the gloss.",
    "alphabet": "Identify this ASL handshape. Return just the letter or dataset label.",
}
PILOT = {"how2sign": 1024, "openasl": 8, "asl-citizen": 6, "wlasl": 4, "ms-asl": 2, "asl-alphabet": 4}
VALIDATION = {"how2sign": 16, "openasl": 16}


@dataclass(frozen=True)
class Row:
    task: str
    split: str
    index: int  # zero-based in the task manifest, never a per-source offset
    record: dict
    target: str

    @property
    def source(self):
        return self.record["dataset"]

    @property
    def shard(self):
        return f"{self.task}-{self.index // BLOCK:06}.safetensors"


def classifier(selection=SELECTION):
    data = orjson.loads((selection / "classifier.json").read_bytes())
    classes = data["word_classes"]
    payload = orjson.dumps([(x["key"], x["sources"]) for x in classes], option=orjson.OPT_SORT_KEYS)
    if hashlib.sha256(payload).hexdigest() != data["mapping_sha256"]:
        raise ValueError("Word classifier digest mismatch")
    for i, word in enumerate(classes):
        if word["id"] != i or any(data["source_to_word"][s["dataset"]][s["label"]] != i
                                  for s in word["sources"]):
            raise ValueError("Word mapping order or alias mismatch")
    return data


def target_for(task, row, mapping):
    if task == "words":
        i = mapping["source_to_word"][row["dataset"]][row["label"]]
        if i is None or i != row["word_id"]:
            raise ValueError("Unknown or mismatched word ID")
        return mapping["word_classes"][i]["display"]
    if task == "alphabet":
        if mapping["alphabet_classes"][row["label"]] != row["alphabet_id"]:
            raise ValueError("Alphabet mapping mismatch")
        return row["label"]
    return row["text"].strip()


def select(split, seed, selection=SELECTION):
    """Fixed pilot. Stratify by frame count within each sentence source, a duration proxy."""
    if split not in ("train", "val"):
        raise ValueError("Test and diagnostic rows are sealed")
    counts = PILOT if split == "train" else VALIDATION
    rng = random.Random(seed)
    mapping = classifier(selection)
    groups = defaultdict(list)
    for task in TASKS if split == "train" else ("sentences",):
        with (selection / f"{task}_{split}.jsonl").open("rb") as src:
            for index, line in enumerate(src):
                record = orjson.loads(line)
                source = record["dataset"]
                if source not in counts:
                    raise ValueError(f"Unexpected dataset {source}")
                target = target_for(task, record, mapping)
                if not target:
                    raise ValueError("Empty training or validation target")
                groups[source].append(Row(task, split, index, record, target))
    result = []
    for source, n in counts.items():
        pool = groups.pop(source)
        if len(pool) < n:
            raise ValueError(f"Insufficient examples in {source}")
        rng.shuffle(pool)
        if pool[0].task == "sentences":
            if not all(r.record.get("frames", 0) > 0 for r in pool):
                raise ValueError("Missing duration proxy")
            pool.sort(key=lambda r: r.record["frames"])
            result.extend(pool[rng.randrange(i * len(pool) // n, (i + 1) * len(pool) // n)] for i in range(n))
        else:
            result.extend(pool[:n])
    return result


def pilot(seed, selection=SELECTION):
    train, val = select("train", seed, selection), select("val", seed, selection)
    for key in ("source", "sha256"):
        if {r.record[key] for r in train}.intersection(r.record[key] for r in val):
            raise ValueError(f"Pilot split leakage on {key}")
    return train, val


@dataclass
class Clip:
    row: Row
    features: torch.Tensor
    grid: tuple
    times: tuple


def checked_clip(row, features, grid, indices, times):
    t, h, w = grid
    still = row.task == "alphabet"
    limit = {"alphabet": 1, "words": 8, "sentences": 16}[row.task]
    count = 1 if still else 2 * t
    if (h, w) != (14, 14) or type(t) is not int or not 1 <= t <= limit:
        raise ValueError("Unexpected cached grid")
    if len(times) != count or len(indices) != count:
        raise ValueError("Timeline length mismatch")
    for values in (indices, times):
        if values[0] != 0 or not all(map(math.isfinite, values)) or list(values) != sorted(values):
            raise ValueError("Invalid feature timeline")
    if any(type(i) is not int for i in indices):
        raise ValueError("Invalid frame index")
    if features.shape != (49 * t, 4096) or features.dtype != torch.bfloat16:
        raise ValueError("Feature shape or dtype mismatch")
    if not torch.isfinite(features).all():
        raise ValueError("Non-finite visual features")
    return Clip(row, features, tuple(grid), tuple(times))


def read_clip(folder, row):
    """Open the correct original shard, touching just this sample's tensor pages."""
    if row.split != "train":
        raise ValueError("Training reader accepts only training rows")
    return _read_feature(folder, row)


def read_validation_clip(root, row):
    """Read by original validation offset, even when the pilot selects a subset."""
    if row.split != "val" or row.task not in ("sentences", "words"):
        raise ValueError("Expected a validation row")
    return _read_feature(root / row.task, row)


def _read_feature(folder, row):
    slot = row.index % BLOCK
    with safe_open(folder / row.shard, framework="pt", device="cpu") as shard:
        return _from_shard(shard, _metadata(shard), slot, row)


def _metadata(shard):
    meta = shard.metadata()
    rows = orjson.loads(meta["rows"])
    if meta["revision"] != REV or len(rows) != len(shard.keys()):
        raise ValueError("Cache revision or row count mismatch")
    return rows


def _from_shard(shard, rows, slot, row):
    entry = rows[slot]
    if entry[:4] != [row.task, row.source, row.record["id"], row.record["sha256"]]:
        raise ValueError(f"Manifest mismatch at {row.shard} row {slot}")
    return checked_clip(row, shard.get_tensor(str(slot)), *entry[4:])


def iter_evaluation_features(training, split, task):
    """Stream one held-out task in manifest order without targets or any video decoder."""
    import validation_cache as vc
    if split not in ("val", "test") or task not in vc.TASKS:
        raise ValueError("Expected a held-out sentence or word split")
    test = split == "test"
    root = vc.validated_folder(training, test=test)
    for kind, index, items in vc.batches(BLOCK, test=test):
        if kind != task:
            continue
        path = root / task / f"{task}-{index:06}.safetensors"
        with safe_open(path, framework="pt", device="cpu") as shard:
            metadata = _metadata(shard)
            if len(metadata) != len(items):
                raise ValueError(f"Incorrect row count in {path.name}")
            for slot, (_, record) in enumerate(items):
                if record.get("split", split) != split:
                    raise ValueError(f"Incorrect split in {path.name}")
                row = Row(task, split, index * BLOCK + slot, record, "")
                yield _from_shard(shard, metadata, slot, row)


@contextmanager
def training_io():
    """Own reader and upload threads for the entire supervised worker lifetime."""
    with ExitStack() as stack:
        pools = {}
        token = _worker_pools.set((stack, pools))
        try:
            yield
        finally:
            _worker_pools.reset(token)


@contextmanager
def io_pool(role, workers):
    # The sampler owns this context. Only the submitted work runs off-thread.
    owner = _worker_pools.get()
    if owner is None:
        # Standalone tools must release their threads when the iterator closes.
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix=role) as pool:
            yield pool
        return
    stack, pools = owner
    key = role, workers
    if key not in pools:
        pools[key] = stack.enter_context(ThreadPoolExecutor(max_workers=workers,
                                                           thread_name_prefix=role))
    yield pools[key]


def prefetch(rows, read, workers, depth):
    """Queue raw clips in sampler order. Keep alignment and CUDA out of this pool."""
    if not 1 <= workers <= 20:
        raise ValueError("Expected 1–20 reader threads")
    ceiling = PREFETCH_CLIPS if _worker_pools.get() is not None else 2 * workers
    with io_pool("ASL-read", workers) as pool:
        source = iter(rows)
        pending = deque()
        exhausted = False

        def fill(limit):
            nonlocal exhausted
            while not exhausted and len(pending) < limit:
                try:
                    row = next(source)
                except StopIteration:
                    exhausted = True
                    break
                pending.append(pool.submit(read, row))

        try:
            fill(max(1, min(ceiling, depth())))
            while pending:
                ready = pending.popleft().result()
                # Refill before yielding the last clip of a window so all 64
                # reads can overlap the next update. Shrink by draining first.
                fill(max(1, min(ceiling, depth())))
                yield ready
                del ready
        finally:
            for future in pending:
                future.cancel()
            wait([future for future in pending if not future.cancelled()])


class Prompt:
    """Use the installed native chat template and direct-answer mode for ASL tasks."""
    def __init__(self, tokenizer):
        self.tok = tokenizer
        self.sentence_history_dropout = 0.0
        self.eos = tokenizer.eos_token_id
        self.pad = tokenizer.pad_token_id
        self.image = tokenizer.convert_tokens_to_ids("<|image_pad|>")
        self.video = tokenizer.convert_tokens_to_ids("<|video_pad|>")
        self.stops = [self.eos, tokenizer.convert_tokens_to_ids("<|im_end|>")]
        if None in (self.pad, self.image, self.video, *self.stops):
            raise ValueError("Missing Qwen special tokens")
        self.templates = {}
        for task, text in PROMPTS.items():
            kind = "image" if task == "alphabet" else "video"
            msg = [{"role": "user", "content": [{"type": kind}, {"type": "text", "text": text}]}]
            template = tokenizer.apply_chat_template(msg, tokenize=False, add_generation_prompt=True,
                                                     enable_thinking=False)
            marker = f"<|vision_start|><|{kind}_pad|><|vision_end|>"
            if template.count(marker) != 1:
                raise ValueError("Unsupported visual prompt template")
            self.templates[task] = template.split(marker)

    def encode(self, clip, *, with_target):
        if with_target and clip.row.split == "test":
            raise ValueError("Test features are generation-only")
        task = clip.row.task
        before, after = self.templates[task]
        if task == "alphabet":
            visual = "<|vision_start|>" + "<|image_pad|>" * 49 + "<|vision_end|>"
        else:
            # Native temporal merge uses the midpoint of each pair. Retain real
            # presentation times from decode, including variable frame rates.
            patch = "<|vision_start|>" + "<|video_pad|>" * 49 + "<|vision_end|>"
            visual = "".join(f"<{(a+b)/2:.1f} seconds>" + patch for a, b in zip(
                clip.times[::2], clip.times[1::2], strict=True))
        prompt = self.tok.encode(before + visual + after, add_special_tokens=False)
        if prompt.count(self.image if task == "alphabet" else self.video) != len(clip.features):
            raise ValueError("Visual placeholder count mismatch")
        answer = []
        if with_target:
            answer = self.tok.encode(clip.row.target, add_special_tokens=False)
            if not answer or set(answer).intersection(self.tok.all_special_ids):
                raise ValueError("Empty target or embedded control token")
            answer.append(self.eos)
        if len(prompt) + len(answer) > self.tok.model_max_length:
            raise ValueError("Context overflow, refusing to truncate")
        return prompt + answer, [-100] * len(prompt) + answer

    def batch(self, clips, *, with_target=True):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

        # Reuse HF's exact position logic without allocating another 9B model.
        class Rope:
            config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))
            get_vision_position_ids = Qwen3_5Model.get_vision_position_ids

        sequences = [self.encode(c, with_target=with_target) for c in clips]
        length = max(len(ids) for ids, _ in sequences)
        ids = torch.full((len(clips), length), self.pad, dtype=torch.long)
        labels = torch.full_like(ids, -100)
        mask = torch.zeros_like(ids)
        grids = [c.grid for c in clips]
        for i, (tokens, targets) in enumerate(sequences):
            ids[i, :len(tokens)] = torch.tensor(tokens)
            labels[i, :len(tokens)] = torch.tensor(targets)
            mask[i, :len(tokens)] = 1

        def grids_for(stills):
            subset = [c.grid for c in clips if (c.row.task == "alphabet") == stills]
            return torch.tensor(subset) if subset else None

        kinds = (ids == self.image).long() + 2 * (ids == self.video).long()
        rope, _ = Qwen3_5Model.get_rope_index(
            Rope(), ids, kinds, image_grid_thw=grids_for(True),
            video_grid_thw=grids_for(False), attention_mask=mask)
        linear = (mask.cumsum(1) - 1).clamp_min(0) * mask
        data = dict(input_ids=ids, attention_mask=mask,
                    position_ids=torch.cat([linear.unsqueeze(0), rope]),
                    features=[c.features for c in clips], grids=grids)
        if with_target:
            data["labels"] = labels
            if self.sentence_history_dropout:
                rates = [self.sentence_history_dropout
                         if c.row.split == "train" and c.row.task == "sentences" else 0.
                         for c in clips]
                if any(rates):
                    data["history_dropout"] = torch.tensor(rates, dtype=torch.float32)
        return data
