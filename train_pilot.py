"""Shared training steps and a strictly one-epoch pilot worker."""
from __future__ import annotations

import gc
import hashlib
import itertools
import json
import math
import os
import random
import time
from contextlib import contextmanager
from collections import defaultdict
from dataclasses import asdict, dataclass

import psutil
import torch

from control import ROOT, RUN, MEMORY_EXIT
from download_qwen import DEST, REV
from epochs import EpochStore, digest
from storage_paths import FEATURES, SELECTION
from train_dashboard import Telemetry
from train_data import (Prompt, checked_clip, pilot, prefetch, read_clip, read_validation_clip,
                        training_io)
import validation_cache as vc
from train_model import MODEL_SETTINGS, load_model
from train_vocab import OUTPUTS, load_map, prepare_vocab
import qwen_runtime
from pilot_step import update, keep_activations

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
    kernel_profile: str = "reference"
    preload: bool = False
    gpu_lookup: bool = False
    resident_blocks: int = 0
    mtp_mode: str = "off"


def fingerprint(settings, cache_id, vocab_dir):
    paths = [ROOT / f for f in ("train_pilot.py", "train_data.py", "train_model.py", "train_vocab.py",
                                 "requirements-v2.txt", "epochs.py", "qwen_runtime.py",
                                 "pilot_preload.py", "pilot_step.py", "qwen_mtp.py", "requirements-fastpath.txt",
                                 "control.py", "train_launch.py")]
    paths.extend([SELECTION / "classifier.json", SELECTION / "sentences_val.jsonl", ROOT / "validation_cache.py",
                  vocab_dir / "manifest.json", DEST.parent / "verified.json"])
    spec = {"revision": REV, "features": cache_id, "settings": asdict(settings),
            "model": {**MODEL_SETTINGS, "embedding": "cuda-bf16" if settings.gpu_lookup else "cpu-bf16"},
            "files": {p.name: digest(p) for p in paths}}
    job = vc.read_plan()
    spec["validation_features"] = job["spec"]["signature"] if job else "direct"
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
        psutil.cpu_percent()

    def available(self):
        return psutil.virtual_memory().available / GIB

    def free(self):
        return torch.cuda.mem_get_info()[0] / GIB

    def batch_free(self):
        """Estimate headroom for microbatch sizing without reserving device memory."""
        reusable = max(0, torch.cuda.memory_reserved()-torch.cuda.memory_allocated()) / GIB
        return self.free() + reusable

    def check(self):
        """Compatibility hook. Allocation failures propagate to memory_exit."""

    def depth(self):
        # The raw CPU queue may shrink under pressure. GPU staging stays one batch ahead.
        return max(1, int(self.available() * GIB) // (16 * 49 * 4096 * 2))

    def sample(self):
        mem = psutil.virtual_memory()
        free, total = torch.cuda.mem_get_info()
        return dict(cpu_pct=psutil.cpu_percent(), gpu_pct=self.nv.nvmlDeviceGetUtilizationRates(self.handle).gpu,
                    ram_gib=(mem.total-mem.available)/GIB, free_ram_gib=mem.available/GIB,
                    vram_gib=(total-free)/GIB, free_vram_gib=free/GIB,
                    peak_vram_gib=torch.cuda.max_memory_reserved()/GIB)


def validation_features(rows, resources, cache):
    """Use the verified validation cache when configured. Never substitute test data."""
    if any(row.split != "val" or row.task != "sentences" for row in rows):
        raise ValueError("Expected held-out validation sentences")
    if vc.read_plan():
        root = vc.validated_folder(cache)
        print(f"Reading frozen validation features from {root}", flush=True)
        clips = []
        for row in rows:
            resources.check()
            clips.append(read_validation_clip(root, row))
        return clips
    # Workstations without a validation cache can still run from the source clips.
    import vision_features as vf
    from cache_attention import batch_spatial_attention
    visual = vf.load_vision()
    batch_spatial_attention(visual)
    processor = vf.Qwen3VLVideoProcessor.from_pretrained(DEST, local_files_only=True)
    clips = []
    with torch.inference_mode():
        for row in rows:
            resources.check()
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


def validation_targets(batch, generated_inputs):
    """The same clip is scored after generation. Only the frozen video is shared."""
    if (batch["grids"] != generated_inputs["grids"]
            or len(batch["features"]) != len(generated_inputs["features"])):
        raise ValueError("Validation video grids differ")
    labeled = transfer({k: v for k, v in batch.items() if k != "features"})
    labeled["features"] = generated_inputs["features"]
    return labeled


def timed_windows(stream, size):
    """Measure only time spent collecting an ordered CPU window on the caller."""
    windows = itertools.batched(stream, size)
    while True:
        start = time.perf_counter()
        window = next(windows, None)
        if window is None:
            return
        yield window, time.perf_counter() - start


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

    def snapshot(self):
        return dict(done=self.done, total=self.total, tokens=self.tokens,
                    weighted=self.weighted, elapsed=time.monotonic()-self.start)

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
    def __init__(self, settings, resources, cache, spec, tokenizer, train, validation, attempt, *,
                 low_memory=False, folder=FOLDER, total_steps=None):
        self.cfg, self.resources, self.cache, self.spec = settings, resources, cache, spec
        self.prompt = Prompt(tokenizer)
        self.train_rows, self.val_clips, self.attempt = train, validation, attempt
        self.telemetry = Telemetry(folder)
        self.telemetry.context = {"stage": "Pilot", "epochs": 1}
        self.model = load_model(load_map(), guard=resources.check)
        self.kernel_calls = qwen_runtime.configure_decoder(settings.kernel_profile)
        self.low_memory = low_memory
        if settings.gpu_lookup and not low_memory:
            qwen_runtime.use_gpu_lookup(self.model, resources)
        keep = 0 if low_memory else settings.resident_blocks
        keep_activations(self.model, keep)
        print(f"Resident blocks {keep} | Memory recovery {low_memory}", flush=True)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optim = torch.optim.AdamW(self.params, lr=settings.lr)
        steps = total_steps or math.ceil(len(train) / settings.effective_batch)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optim, lambda i: learning_rate_factor(i, steps, settings.warmup))
        self.step = self.stale = 0
        self.best = -math.inf
        self.sampler = random.Random(settings.seed)

    def restore(self, path):
        if path is None:
            return
        state = torch.load(path, map_location="cpu", weights_only=True)
        self._restore_state(state)

    def _restore_state(self, state):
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

    def _training_state(self):
        self.resources.check()
        return dict(spec=self.spec, modules=self.model.trainable_state(),
                    optimizer=self.optim.state_dict(), scheduler=self.scheduler.state_dict(),
                    step=self.step, stale=self.stale, best=self.best, sampler=self.sampler.getstate(),
                    random=random.getstate(), cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(),
                    scaler=None)  # BF16 autocast does not use a loss scaler.

    def save(self, stream):
        torch.save(dict(**self._training_state(), interface=interface_files(self.spec),
                        predictions=getattr(self, "predictions", []),
                        grounding_controls=getattr(self, "grounding_controls", [])), stream)

    def train(self, epoch):
        self.model.train()
        rows = list(self.train_rows)
        self.sampler.shuffle(rows)
        meter = Meter(self, "training", epoch, len(rows))
        stream = prefetch(rows[meter.done:], lambda row: read_clip(self.cache, row),
                          self.cfg.readers, self.resources.depth)
        upload = torch.cuda.Stream() if self.cfg.preload and not self.low_memory else None
        maximum = 1 if self.low_memory else self.cfg.max_microbatch
        alignment = getattr(self, "alignment", None)
        for window, wait_s in timed_windows(stream, self.cfg.effective_batch):
            started = time.perf_counter()

            def apply_window():
                if alignment is not None:
                    alignment.prepare(window)
                groups = microbatches(window, maximum, self.resources.batch_free, first=self.step == 0)
                return update(self.model, self.optim, self.scheduler, groups, self.prompt,
                              self.resources, upload, self.cfg.grad_clip, alignment=alignment,
                              defer_record=False)

            loss, n_tokens, _ = apply_window()
            self.step += 1
            self.telemetry.loader_wait(epoch, self.attempt, self.step, len(window),
                                       wait_s, time.perf_counter() - started)
            meter.log(len(window), n_tokens, loss)
        self.optim.zero_grad(set_to_none=True)
        self.train_stats = dict(train_loss=meter.weighted / meter.tokens, train_clips=meter.done,
                                train_tokens=meter.tokens, train_seconds=time.monotonic()-meter.start)
        if alignment is not None:
            self.train_stats["alignment"] = alignment.summary(meter.tokens)

    @torch.inference_mode()
    def validate(self, epoch):
        self.model.eval()
        meter = Meter(self, "validation", epoch, len(self.val_clips))
        pairs = defaultdict(list)
        self.predictions = []
        panel = None
        if "grounding" in self.spec:
            from grounding_panel import ValidationPanel
            panel = ValidationPanel(self.val_clips)
        quality = {}
        truncated = 0
        draft = None
        stats = dict(accepted=0, proposed=0)
        if self.cfg.mtp_mode != "off":
            import qwen_mtp
            torch.cuda.empty_cache()
            draft = qwen_mtp.load_draft(self.model, self.resources)
        def evaluate(clip):
            self.resources.check()
            # Never send reference tokens or their positions to generation.
            with torch.autocast("cuda", dtype=torch.bfloat16):
                args = dict(**transfer(self.prompt.batch([clip], with_target=False)),
                            eos_token_id=self.prompt.stops, max_new_tokens=self.cfg.max_new_tokens,
                            guard=self.resources.check)
                if draft is None:
                    pred = self.model.generate(**args)
                else:
                    pred = qwen_mtp.generate(self.model, draft, **args, stats=stats,
                                             serial=self.cfg.mtp_mode == "serial")
                self.resources.check()
                batch = self.prompt.batch([clip])
                labeled = validation_targets(batch, args)
                loss = self.model(**labeled).item()
            if not math.isfinite(loss):
                raise FloatingPointError("Invalid validation loss")
            text = self.prompt.tok.decode(pred, skip_special_tokens=True)
            if panel is not None:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    panel.observe(clip, self.model, args, labeled, pred, text, loss, self.prompt.tok)
            return pred, text, loss, (batch["labels"] != -100).sum().item()

        clips = self.val_clips
        if meter.done:
            clips = (clips.from_index(meter.done) if hasattr(clips, "from_index")
                     else itertools.islice(clips, meter.done, None))
        for clip in clips:
            pred, text, loss, count = evaluate(clip)
            pairs[clip.row.source].append((text, clip.row.target))
            self.predictions.append(dict(index=clip.row.index, domain=clip.row.source,
                                         text=text, tokens=len(pred), loss=loss))
            truncated += int(len(pred) == self.cfg.max_new_tokens)
            final = meter.done + 1 == meter.total
            if final or (len(pairs) == 2 and (meter.done+1) % (4 if meter.total <= 32 else 64) == 0):
                scores = translation_scores(pairs)
                quality = dict(chrf=scores["chrf"], bleu=scores["bleu"],
                               how2sign=scores["domains"]["how2sign"]["chrf"],
                               openasl=scores["domains"]["openasl"]["chrf"], scored=meter.done+1)
            meter.log(1, count, loss, **quality)
        scores.update(val_loss=meter.weighted / meter.tokens, hit_generation_limit=truncated,
                      val_seconds=time.monotonic()-meter.start, step=self.step, **self.train_stats)
        if draft is not None:
            scores["mtp"] = dict(mode=self.cfg.mtp_mode, **stats)
        if panel is not None:
            scores["grounding_panel"] = panel.summary()
            self.grounding_controls = panel.rows
        self.stale = 0 if scores["chrf"] > self.best else self.stale + 1
        self.best = max(self.best, scores["chrf"])
        scores.update(best=self.best, stale=self.stale)
        return scores


@contextmanager
def memory_exit(journal):
    """Share I/O across epochs, draining workers before reporting memory failures."""
    try:
        with training_io():
            yield
    except (MemoryError, RuntimeError) as error:
        # The Windows CPU allocator can raise RuntimeError rather than MemoryError.
        if not isinstance(error, (MemoryError, torch.OutOfMemoryError)):
            message = str(error).lower()
            if not (("defaultcpuallocator" in message and "allocate" in message)
                    or "cuda out of memory" in message):
                raise
        journal.record("memory_pressure", f"{type(error).__name__} | {error}")
        raise SystemExit(MEMORY_EXIT) from error


def worker():
    profile = qwen_runtime.pilot_profile()
    qwen_runtime.activate(profile)
    import vision_features as vf
    from transformers import AutoTokenizer
    from train_launch import completed_cache

    fast = "0" if profile == "reference" else "1"
    cfg = Settings(kernel_profile=profile, preload=os.getenv("S2S_PRELOAD", fast) == "1",
                   gpu_lookup=os.getenv("S2S_GPU_LOOKUP", fast) == "1",
                   resident_blocks=8 if profile == "fused" else 0, mtp_mode=os.getenv("S2S_MTP", "off"))
    if cfg.mtp_mode not in ("off", "serial", "pair"):
        raise ValueError("Use S2S_MTP=off, serial or pair")
    low_memory = os.getenv("S2S_RECOVER_LOW_MEMORY") == "1"
    print(f"Qwen profile {profile} | CUDA preload {cfg.preload} | GPU lookup {cfg.gpu_lookup}", flush=True)
    cache_id = vf.signature()
    cache = FEATURES / cache_id
    completed_cache(cache, locked=True)
    vocab_dir = prepare_vocab()
    signature, spec = fingerprint(cfg, cache_id, vocab_dir)
    store = EpochStore(FOLDER, signature)
    try:
        if store.latest()[0] >= 1:
            print("Pilot already committed. No further epochs.")
            return
        train, val = pilot(cfg.seed)
        attempt = store.db.execute("SELECT COUNT(*) FROM log WHERE event='epoch_started'").fetchone()[0]
        attempt += 1
        with memory_exit(store.journal), store.epoch() as (epoch, previous, commit):
            if epoch != 1:
                raise RuntimeError("Only the pilot epoch is supported")
            resources = Resources()
            random.seed(cfg.seed)
            torch.manual_seed(cfg.seed)
            tokenizer = AutoTokenizer.from_pretrained(vocab_dir, local_files_only=True)
            print("Preparing validation clips in RAM", flush=True)
            clips = validation_features(val, resources, cache)
            print("Loading compact Qwen decoder and adapters", flush=True)
            run = Pilot(cfg, resources, cache, spec, tokenizer, train, clips, attempt, low_memory=low_memory)
            from benchmark_qwen import trainable_hash
            initial = trainable_hash(run.model)
            print("Initial trainable weights", initial, flush=True)
            tiny = RUN / "preflight/tiny_fit.json"
            if tiny.is_file():
                check = json.loads(tiny.read_bytes())
                if not (check["passed"] and check["cache"] == cache_id and check["initial"] == initial):
                    raise RuntimeError("Pilot initialization differs from the verified tiny fit")
            run.restore(previous)
            run.train(epoch)
            scores = run.validate(epoch)
            scores["initial"] = initial
            commit(run.save, scores)
            _, path, _ = store.latest()
            run.telemetry.checkpoint(epoch, path, scores["chrf"])
            run.telemetry.summary(epoch, scores)
            print(json.dumps(scores), flush=True)
    finally:
        store.db.close()
