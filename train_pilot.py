"""One supervised Qwen pilot epoch only. Importing this file never starts a job."""
from __future__ import annotations

import gc
import hashlib
import itertools
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass

import psutil
import torch

from control import ROOT, RUN
from download_qwen import DEST, REV
from epochs import EpochStore, digest
from storage_paths import FEATURES, SELECTION
from train_dashboard import Telemetry
from train_data import Prompt, checked_clip, pilot, prefetch, read_clip
from train_model import MODEL_SETTINGS, load_model
from train_vocab import OUTPUTS, load_map, prepare_vocab

GIB = 2**30
FOLDER = RUN / "train"


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    readers: int = 4
    max_microbatch: int = 4
    effective_batch: int = 16
    lr: float = 1e-4
    warmup: float = 0.05
    grad_clip: float = 1.0
    max_new_tokens: int = 128


def fingerprint(settings, cache_id, vocab_dir):
    paths = [ROOT / f for f in ("train_pilot.py", "train_data.py", "train_model.py", "train_vocab.py",
                                 "requirements-v2.txt", "epochs.py")]
    paths.extend([SELECTION / "classifier.json", SELECTION / "sentences_val.jsonl",
                  vocab_dir / "manifest.json", DEST.parent / "verified.json"])
    spec = {"revision": REV, "features": cache_id, "settings": asdict(settings),
            "model": MODEL_SETTINGS, "files": {p.name: digest(p) for p in paths}}
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(), spec


def interface_files(spec):
    """Bundle the exact tokenizer, ID maps, processor and classifier for later export."""
    folder = prepare_vocab()
    files = {name: (folder / name).read_bytes() for name in (*OUTPUTS, "manifest.json")}
    files["classifier.json"] = (SELECTION / "classifier.json").read_bytes()
    for name in ("manifest.json", "classifier.json"):
        if hashlib.sha256(files[name]).hexdigest() != spec["files"][name]:
            raise ValueError("Vocabulary or classifier changed mid-run")
    return files


def learning_rate_factor(index, steps, warmup):
    # LambdaLR calls the function for index zero before the first optimizer update.
    # Give that update a nonzero warmup rate. Reach zero after the final update.
    ramp = max(1, math.ceil(steps * warmup))
    if index < ramp:
        return (index + 1) / ramp
    return .5 * (1 + math.cos(math.pi * min(1, (index + 1 - ramp) / max(1, steps + 1 - ramp))))


def microbatch_cap(clip, free_vram, maximum):
    # Replica pressure is driven primarily by the merged visual token count.
    cost_cap = 1 if len(clip.features) > 392 else 2 if len(clip.features) > 49 else 4
    pressure_cap = 1 if free_vram < 4 else 2 if free_vram < 5 else 4
    return min(maximum, pressure_cap, cost_cap)


def microbatches(window, maximum, free_vram, first=False):
    """Only reorder within a single optimizer update, never drop a partial group."""
    clips = sorted(window, key=lambda c: len(c.features), reverse=True)
    start = 0
    while start < len(clips):
        size = 1 if first else microbatch_cap(clips[start], free_vram(), maximum)
        first = False
        yield clips[start:start + size]
        start += size


class Resources:
    def __init__(self):
        import pynvml as nv
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA support required")
        nv.nvmlInit()
        self.nv = nv
        self.handle = nv.nvmlDeviceGetHandleByIndex(0)
        free, total = torch.cuda.mem_get_info()
        cap = min(13 * GIB, free - 2.5 * GIB)
        if cap < 10 * GIB or self.available() < 25:
            raise MemoryError("Insufficient room for the pilot and desktop reserves")
        torch.cuda.set_per_process_memory_fraction(cap / total)
        psutil.cpu_percent()

    def available(self):
        return psutil.virtual_memory().available / GIB

    def free(self):
        return torch.cuda.mem_get_info()[0] / GIB

    def check(self):
        if self.available() < 21 or self.free() < 2.35:
            raise MemoryError("Protecting 20 GiB RAM and 2.2 GiB VRAM reserves")

    def depth(self):
        return 1 if self.available() < 23 else 4 if self.available() < 26 else 40

    def sample(self):
        mem = psutil.virtual_memory()
        free, total = torch.cuda.mem_get_info()
        return dict(cpu_pct=psutil.cpu_percent(), gpu_pct=self.nv.nvmlDeviceGetUtilizationRates(self.handle).gpu,
                    ram_gib=(mem.total-mem.available)/GIB, free_ram_gib=mem.available/GIB,
                    vram_gib=(total-free)/GIB, free_vram_gib=free/GIB,
                    peak_vram_gib=torch.cuda.max_memory_reserved()/GIB)


def validation_features(rows, resources):
    """Use held-out sources on E, keep only the pilot features in RAM, then unload vision."""
    import vision_features as vf
    from cache_attention import batch_spatial_attention
    visual = vf.load_vision()
    batch_spatial_attention(visual)
    processor = vf.Qwen3VLVideoProcessor.from_pretrained(DEST, local_files_only=True)
    clips = []
    with torch.inference_mode():
        for row in rows:
            resources.check()
            if row.split != "val" or row.task != "sentences":
                raise ValueError("Expected held-out sentence")
            decoded = vf.decode((row.task, row.record))
            features, grids = vf.encode(visual, processor, [decoded], gpu_processor=True)
            clips.append(checked_clip(row, features, grids[0], decoded[1], decoded[2]))
    del visual, processor
    gc.collect()
    torch.cuda.empty_cache()
    return clips


def transfer(batch):
    return {k: v.cuda() if torch.is_tensor(v) else [x.cuda() for x in v] if k == "features" else v
            for k, v in batch.items()}


def translation_scores(pairs):
    from sacrebleu import corpus_bleu, corpus_chrf
    if set(pairs) != {"how2sign", "openasl"}:
        raise ValueError("Both validation domains required")
    scores = {}
    for domain, rows in pairs.items():
        predictions, references = zip(*rows)
        scores[domain] = dict(count=len(rows), chrf=corpus_chrf(predictions, [references]).score,
                              bleu=corpus_bleu(predictions, [references]).score,
                              empty=sum(not p.strip() for p in predictions))
    means = {key: sum(s[key] for s in scores.values()) / len(scores) for key in ("chrf", "bleu")}
    return dict(**means, domains=scores)


class Meter:
    def __init__(self, worker, phase, epoch, total):
        self.worker, self.phase = worker, phase
        self.epoch, self.total = epoch, total
        self.start = time.monotonic()
        self.done = self.tokens = self.weighted = 0
        self.log()

    def log(self, n=0, tokens=0, loss=0., **quality):
        self.done += n
        self.tokens += tokens
        self.weighted += loss * tokens
        seconds = max(1e-6, time.monotonic() - self.start)
        worker = self.worker
        worker.resources.check()
        worker.telemetry.record(
            self.phase, epoch=self.epoch, done=self.done, total=self.total,
            attempt=worker.attempt, step=worker.step, lr=worker.optim.param_groups[0]["lr"],
            clips_s=self.done / seconds, tokens_s=self.tokens / seconds,
            loss=self.weighted / self.tokens if self.tokens else None,
            eta_s=(self.total-self.done) * seconds / self.done if self.done else None,
            **quality, **worker.resources.sample())


class Pilot:
    def __init__(self, settings, resources, cache, spec, tokenizer, train, validation, attempt):
        self.cfg, self.resources, self.cache, self.spec = settings, resources, cache, spec
        self.prompt = Prompt(tokenizer)
        self.train_rows, self.val_clips, self.attempt = train, validation, attempt
        self.telemetry = Telemetry(FOLDER)
        self.model = load_model(load_map(), guard=resources.check)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optim = torch.optim.AdamW(self.params, lr=settings.lr)
        steps = math.ceil(len(train) / settings.effective_batch)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optim, lambda i: learning_rate_factor(i, steps, settings.warmup))
        self.step = self.stale = 0
        self.best = -math.inf
        self.sampler = random.Random(settings.seed)

    def restore(self, path):
        if path is None:
            return
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["spec"] != self.spec:
            raise ValueError("Mismatched checkpoint configuration")
        self.model.restore_trainable(state["modules"])
        self.optim.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.step, self.stale, self.best = state["step"], state["stale"], state["best"]
        self.sampler.setstate(state["sampler"])
        random.setstate(state["random"])
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["cuda"])

    def save(self, stream):
        self.resources.check()
        torch.save(dict(spec=self.spec, interface=interface_files(self.spec), modules=self.model.trainable_state(),
                        optimizer=self.optim.state_dict(), scheduler=self.scheduler.state_dict(),
                        step=self.step, stale=self.stale, best=self.best, sampler=self.sampler.getstate(),
                        random=random.getstate(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                        scaler=None), stream)  # BF16 autocast does not use a loss scaler.

    def train(self, epoch):
        self.model.train()
        rows = list(self.train_rows)
        self.sampler.shuffle(rows)
        meter = Meter(self, "training", epoch, len(rows))
        stream = prefetch(rows, lambda row: read_clip(self.cache, row), self.cfg.readers, self.resources.depth)
        for window in itertools.batched(stream, self.cfg.effective_batch):
            self.optim.zero_grad(set_to_none=True)
            n_tokens = 0
            weighted = 0.
            for clips in microbatches(window, self.cfg.max_microbatch, self.resources.free, first=self.step == 0):
                self.resources.check()
                batch = self.prompt.batch(clips)
                count = (batch["labels"] != -100).sum().item()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = self.model(**transfer(batch))
                if not torch.isfinite(loss):
                    raise FloatingPointError("Invalid training loss")
                (loss * count).backward()
                weighted += loss.item() * count
                n_tokens += count
                del loss
                self.resources.check()
            for param in self.params:
                if param.grad is None:
                    raise RuntimeError("Disconnected trainable parameter")
                param.grad.div_(n_tokens)
            torch.nn.utils.clip_grad_norm_(self.params, self.cfg.grad_clip, error_if_nonfinite=True)
            self.optim.step()
            self.scheduler.step()
            self.step += 1
            meter.log(len(window), n_tokens, weighted / n_tokens)
        self.optim.zero_grad(set_to_none=True)

    @torch.inference_mode()
    def validate(self, epoch):
        self.model.eval()
        meter = Meter(self, "validation", epoch, len(self.val_clips))
        pairs = defaultdict(list)
        truncated = 0
        for clip in self.val_clips:
            self.resources.check()
            # Never send reference tokens or their positions to generation.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = self.model.generate(**transfer(self.prompt.batch([clip], with_target=False)),
                                           eos_token_id=self.prompt.stops, max_new_tokens=self.cfg.max_new_tokens)
                batch = self.prompt.batch([clip])
                loss = self.model(**transfer(batch)).item()
            if not math.isfinite(loss):
                raise FloatingPointError("Invalid validation loss")
            text = self.prompt.tok.decode(pred, skip_special_tokens=True)
            pairs[clip.row.source].append((text, clip.row.target))
            truncated += int(len(pred) == self.cfg.max_new_tokens)
            final = meter.done + 1 == meter.total
            scores = translation_scores(pairs) if final else {}
            meter.log(1, (batch["labels"] != -100).sum().item(), loss,
                      **{k: scores[k] for k in ("chrf", "bleu") if final})
        scores.update(val_loss=meter.weighted / meter.tokens, hit_generation_limit=truncated)
        self.stale = 0 if scores["chrf"] > self.best else self.stale + 1
        self.best = max(self.best, scores["chrf"])
        return scores


def worker():
    if not os.environ.get("S2S_PARENT"):
        raise RuntimeError("Launch through the pilot supervisor")
    # vision_features installs the parent guard on import.
    import vision_features as vf
    from transformers import AutoTokenizer
    from train_launch import completed_cache

    cfg = Settings()
    cache_id = vf.signature()
    cache = FEATURES / cache_id
    completed_cache(cache)
    vocab_dir = prepare_vocab()
    signature, spec = fingerprint(cfg, cache_id, vocab_dir)
    store = EpochStore(FOLDER, signature)
    try:
        if store.latest()[0] >= 1:
            print("Pilot already committed. No further epochs.")
            return
        train, val = pilot(cfg.seed)
        attempt = store.db.execute("SELECT COUNT(*) FROM log WHERE event='epoch_started'").fetchone()[0] + 1
        with store.epoch() as (epoch, previous, commit):
            if epoch != 1:
                raise RuntimeError("Only the pilot epoch is supported")
            resources = Resources()
            random.seed(cfg.seed)
            torch.manual_seed(cfg.seed)
            tokenizer = AutoTokenizer.from_pretrained(vocab_dir, local_files_only=True)
            print("Preparing validation clips in RAM", flush=True)
            clips = validation_features(val, resources)
            print("Loading compact Qwen decoder and adapters", flush=True)
            run = Pilot(cfg, resources, cache, spec, tokenizer, train, clips, attempt)
            run.restore(previous)
            run.train(epoch)
            scores = run.validate(epoch)
            commit(run.save, scores)
            _, path, _ = store.latest()
            run.telemetry.checkpoint(epoch, path, scores["chrf"])
            print(json.dumps(scores), flush=True)
    except (MemoryError, torch.cuda.OutOfMemoryError) as error:
        store.journal.record("memory_pressure", str(error))
        store.journal.send("pause")
        # The supervisor terminates this worker and releases the CUDA context.
        while True:
            time.sleep(1)
    finally:
        store.db.close()
