"""A separate post-Base training stage. No registration with the live trainer."""

from contextlib import closing
from dataclasses import asdict, dataclass, replace
import json
import math
import os
import random
import sqlite3
import time
from types import SimpleNamespace

import torch

from control import ROOT, RUN
from epochs import EpochStore, digest
from full_data import VAL, Plan, Validation, population, sample
from grounding import CORRECTION, WORD_LOOPS
from pilot_step import update
from qlora_base import BASE, RULE, choose
from qlora_layers import ALPHA, DROPOUT, RANK, TARGETS, StageModel
from qlora_memory import Residency
from qlora_recovery import Recovery, order_digest
from qlora_pipeline import Alignment, InputWait, VisualPrefixes, window_pipeline
from qlora_preload import preload_stats, training_windows
from qlora_score import queue as queue_cpu_scores
from qlora_targets import TARGETS as REFINEMENT_TARGETS
from qlora_validation import validate_qlora
import qwen_runtime
from storage_paths import FEATURES, SELECTION
from train_data import Prompt, read_clip, read_validation_clip
from train_full import LOADER_POLICY, PAIRING_POLICY, config_hash, recover_curriculum, verify_rate
from train_pilot import (Meter, Pilot, Resources, Settings, fingerprint, interface_files,
                         learning_rate_factor, memory_exit, transfer)
from train_vocab import SIZE, prepare_vocab
import validation_cache as vc
from video_alignment import POLICY, Partners

@dataclass(frozen=True)
class Recipe:
    lr: float
    epochs: int
    patience: int
    pilot: bool = True
    optimized: bool = True
    fused_optimizer: bool = True
    resident: int = 16
    adaptive: bool = True
    cache_rows: int = 40960
    width: int = 1
    audit: bool = True
    overlap: bool = True
    cpu_preload: bool = True
    targeted: bool = True

    def __post_init__(self):
        if (any(type(v) is not int for v in
                (self.epochs, self.patience, self.resident, self.width, self.cache_rows))
                or any(type(v) is not bool for v in
                       (self.pilot, self.optimized, self.fused_optimizer, self.audit, self.adaptive,
                        self.overlap, self.cpu_preload, self.targeted))
                or not math.isfinite(self.lr) or self.lr <= 0 or self.patience < 1
                or not 0 <= self.cache_rows < SIZE
                or self.epochs not in range(3, 9) or self.resident not in (0, 8, 12, 16)
                or self.width not in (1, 2, 4)):
            raise ValueError("Invalid post-Base recipe")

    @property
    def steps(self):
        return 200 if self.pilot else 1000 * self.epochs


def stage_folder(recipe, parent_sha):
    # A changed source signature must fail recovery in this directory instead
    # of silently starting from step zero in a new one.
    return RUN / "qlora96" / config_hash(dict(parent=parent_sha, recipe=asdict(recipe)))


def verified_parent():
    """Check the preserved winner against the completed original journal, read-only."""
    manifest = json.loads((BASE / "manifest.json").read_bytes())
    if manifest.get("version") != 1 or manifest.get("finalized") is not True:
        raise ValueError("V2 Base has not been finalized")
    uri = (RUN / "full" / "control.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("BEGIN")
        rows = db.execute("SELECT * FROM epochs ORDER BY epoch").fetchall()
        if not rows or db.execute("SELECT 1 FROM inflight").fetchone():
            raise ValueError("Unfinished V2 Base run")
        curriculum = recover_curriculum(SimpleNamespace(db=db), Plan(), rows[-1][0])
        if not curriculum.complete:
            raise ValueError("V2 Base curriculum still pending")

    epoch, signature, name, sha, raw = choose(rows)
    if manifest["selection"]["rule"] != RULE or manifest["selection"]["selected"] != epoch:
        raise ValueError("Mismatched user selection policy")
    metrics = json.loads(raw)
    if (manifest.get("epoch"), manifest.get("signature"), manifest.get("checkpoint"),
            manifest.get("sha256"), manifest.get("step")) != (epoch, signature, name, sha, metrics["step"]):
        raise ValueError("Unexpected V2 Base checkpoint")
    path = (BASE / name).resolve()
    if path.parent != BASE.resolve() or digest(path) != sha:
        raise ValueError("Corrupt or misplaced V2 Base checkpoint")
    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    if config_hash(state["spec"]) != signature or state["step"] != metrics["step"]:
        raise ValueError("Parent configuration or step changed")
    predictions = state["predictions"]
    lengths = {p["index"]: p["tokens"] for p in predictions}
    if (len(predictions) != sum(VAL.values()) or set(lengths) != set(range(sum(VAL.values())))
            or any(type(v) is not int or not 0 <= v <= 128 for v in lengths.values())):
        raise ValueError("Invalid validation coverage in V2 Base")
    # Carry forward only the winning weights, never its Adam moments or schedule.
    ref = dict(epoch=epoch, step=state["step"], sha256=sha, signature=signature,
               slots=curriculum.slots[:epoch], chrf=metrics["chrf"])
    return ref, state["spec"], state["interface"], state["modules"], lengths


def specification(recipe, cfg, cache_id, vocab, ref, parent_spec, interface):
    _, spec = fingerprint(cfg, cache_id, vocab)
    files = [ROOT / name for name in (
        "qlora_base.py", "qlora_targets.py",
        "qlora_pipeline.py", "qlora_preload.py", "qlora_recovery.py",
        "control.py", "pilot_preload.py",
        "qlora_layers.py", "qlora_memory.py", "qlora_validation.py", "qlora_stage.py", "full_data.py",
        "train_full.py", "grounding.py", "grounding_panel.py", "video_alignment.py")]
    files += [SELECTION / f"{task}_{split}.jsonl" for task, split in (
        ("alphabet", "train"), ("words", "train"), ("sentences", "train"), ("words", "val"))]
    spec["files"].update({p.name: digest(p) for p in files})
    # Host vs CUDA lookup is a placement change only. Still require the
    # original model settings, BF16 format, row maps and tokenizer bundle.
    placement = parent_spec["model"]["embedding"]
    if (placement not in ("cuda-bf16", "cpu-bf16")
            or dict(spec["model"], embedding=placement) != parent_spec["model"]
            or any(spec[k] != parent_spec[k] for k in ("revision", "features", "validation_features"))
            or any(spec["files"].get(k) != v for k, v in parent_spec["files"].items()
                   if not k.endswith(".py")) or interface_files(spec) != interface):
        raise ValueError("Frozen feature, tokenizer, classifier or model contract changed")
    spec.update(base=ref, recipe=asdict(recipe), stage="QLoRA96", validation=dict(VAL),
                pairing=PAIRING_POLICY,
                loader=dict(LOADER_POLICY, prepared_windows=int(recipe.cpu_preload and recipe.overlap)),
                training_lookup="cached-bf16" if recipe.cache_rows else "cuda-bf16",
                rank=RANK, alpha=ALPHA,
                dropout=DROPOUT, targets=list(TARGETS), history_dropout=0.10,
                grounding=CORRECTION, word_loops=WORD_LOOPS,
                refinement_targets=dict(REFINEMENT_TARGETS) if recipe.targeted else None,
                alignment=dict(POLICY, objective="distinctive_mean_nll_v1"))
    return spec


def require_decode_audit(recipe, spec):
    """Only a matching, fully validated pilot can unlock unaudited batching."""
    if recipe.width == 1 or recipe.audit:
        return
    audit = replace(recipe, pilot=True, audit=True)
    folder = stage_folder(audit, spec["base"]["sha256"])
    uri = (folder / "control.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        row = db.execute("SELECT signature,metrics FROM epochs WHERE epoch=1").fetchone()
    if not row or row[0] != config_hash(dict(spec, recipe=asdict(audit))):
        raise ValueError("Missing a compatible grouped decoding audit")
    scores = json.loads(row[1])
    if (not scores["serial_checked"] or scores["width"] != recipe.width or scores["token_mismatches"]
            or {k: v["count"] for k, v in scores["domains"].items()} != VAL):
        raise ValueError("The pilot did not verify every grouped translation")


class QLoRA(Recovery, Pilot):

    def __init__(self, *args, recipe, modules, lengths, verify_initial, **kwargs):
        super().__init__(*args, **kwargs, total_steps=recipe.steps)
        self.recipe, self.parent_lengths = recipe, lengths
        if recipe.overlap:
            self.prompt.tok = VisualPrefixes(self.prompt.tok)
        cache_rows = 0 if self.low_memory else recipe.cache_rows
        self.model = StageModel(self.model, modules, optimized=recipe.optimized,
                                cache_rows=cache_rows,
                                probe=self.probe if verify_initial else None)
        self.residency = Residency(0 if self.low_memory else recipe.resident, recipe.adaptive, cache_rows)
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self.optim = torch.optim.AdamW(self.params, lr=self.cfg.lr, fused=recipe.fused_optimizer)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optim, lambda i: learning_rate_factor(i, recipe.steps, self.cfg.warmup))
        self.prompt.sentence_history_dropout = self.spec["history_dropout"]

    @torch.inference_mode()
    def probe(self, model):
        """Use the same real, label-free prompts before and after attachment."""
        from grounding_panel import paired_panel

        model.eval()
        panel = paired_panel(self.val_clips.rows)
        if len(panel) != 36:
            raise ValueError("Incomplete grounding panel")
        results = {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for row in self.val_clips.rows:
                if row.index in panel:
                    clip = read_validation_clip(self.val_clips.root, row)
                    inputs = transfer(self.prompt.batch([clip], with_target=False))
                    results[row.index] = model.generate(
                        **inputs, eos_token_id=self.prompt.stops, max_new_tokens=self.cfg.max_new_tokens,
                        guard=self.resources.check)
        return results

    def train(self, epoch):
        self.model.train()
        table = self.model.input_cache
        if table is not None:
            table.begin_training()
        self.residency.counts.clear()
        rows = list(self.train_rows)
        self.sampler.shuffle(rows)
        if self.recipe.pilot:
            rows = rows[:self.recipe.steps * self.cfg.effective_batch]
        self.draw_order = order_digest(rows)
        self.mismatch_rows = []
        self.audit_complete = self.recipe.width > 1 and self.recipe.audit and not self.low_memory
        self.io_stats = dict(preload_stats(), window_s=0., max_window_s=0., input_s=0., first_s=0.,
                             microbatches=0, telemetry_s=0., alignment_log_s=0.)
        meter = Meter(self, "training", epoch, len(rows))
        upload = torch.cuda.Stream() if self.cfg.preload and not self.low_memory else None
        maximum = 1 if self.low_memory else self.cfg.max_microbatch
        stream = training_windows(rows[meter.done:], lambda r: read_clip(self.cache, r),
                                  self.cfg.readers, self.cfg.effective_batch, self.resources.depth,
                                  self.resources.cpu_prompt if upload is not None else None, self.io_stats)
        with closing(stream):
            for window, wait, prepared in stream:
                self._update_window(window, wait, meter, maximum, upload, prepared)
                del window, prepared
        self.optim.zero_grad(set_to_none=True)
        self.train_stats = dict(train_loss=meter.weighted / meter.tokens, train_clips=meter.done,
                                train_tokens=meter.tokens, train_seconds=time.monotonic()-meter.start,
                                alignment=self.alignment.summary(meter.tokens),
                                pipeline=self.io_stats,
                                resident_updates=dict(self.residency.counts),
                                input_rows=table.summary() if table is not None else None)

    def _update_window(self, window, wait, meter, maximum, upload, prepared):
        start = time.perf_counter()
        peak = torch.cuda.max_memory_allocated()
        self.residency.choose(self.model.model, self.resources)

        def apply():
            timing = InputWait()
            with window_pipeline(self, window, maximum, self.recipe.overlap and upload is not None,
                                 prepared) as (groups, prompt):
                loss, tokens, _ = update(self.model, self.optim, self.scheduler, groups, prompt,
                                         self.resources, upload, self.cfg.grad_clip, mark=timing,
                                         fused=self.recipe.fused_optimizer, alignment=self.alignment,
                                         defer_record=True)
            return loss, tokens, timing

        loss, tokens, timing = apply()
        self.residency.observe(peak)
        s = self.io_stats
        # Reuse the scalar already read by update(), including in full mode.
        log_start = time.perf_counter()
        self.alignment.record(self.scheduler.last_epoch, tokens, loss)
        s["alignment_log_s"] += time.perf_counter() - log_start
        self.step += 1
        s["window_s"] += wait
        s["max_window_s"] = max(s["max_window_s"], wait)
        s["input_s"] += timing.elapsed
        s["first_s"] += timing.first
        s["microbatches"] += timing.count
        display = time.perf_counter()
        self.telemetry.loader_wait(meter.epoch, self.attempt, self.step, len(window), wait, display-start)
        meter.log(len(window), tokens, loss)
        s["telemetry_s"] += time.perf_counter()-display

    def validate(self, epoch):
        lookup = "cpu-bf16" if self.low_memory else "cuda-bf16"
        if self.model.input_cache is not None:
            lookup = self.model.input_cache.begin_validation(self.resources)
        width = 1 if self.low_memory else self.recipe.width
        checked = width > 1 and self.recipe.audit
        scores = (super().validate(epoch) if width == 1 else
                  validate_qlora(self, epoch, width, audit=checked))
        scores.update(width=width, serial_checked=checked and self.audit_complete, val_lookup=lookup,
                      token_mismatches=self.mismatch_rows if checked else None)
        return scores


def train_epochs(store, recipe, cfg, cache, resources, spec, tokenizer, modules, lengths):
    last, _, prior = store.latest()
    epochs = 1 if recipe.pilot else recipe.epochs
    if last >= epochs or prior.get("stale", 0) >= recipe.patience:
        return
    plan = Plan()
    prefix = spec["base"]["slots"]
    slots = prefix + [plan.epochs] * epochs
    pools, validation = population()
    val = Validation(vc.validated_folder(cache), validation, cfg.readers, resources)
    partners = Partners(pools, spec["alignment"])
    run = None
    steps = recipe.steps // epochs
    for epoch in range(last + 1, epochs + 1):
        with store.epoch() as (number, previous, commit):
            if number != epoch:
                raise ValueError("Journal changed during setup")
            _, rows, exposure = sample(pools, plan, len(prefix) + epoch, slots=slots)
            attempt = store.db.execute(
                "SELECT COUNT(*) FROM log WHERE event='epoch_started' AND detail=?", (str(epoch),)
            ).fetchone()[0]
            if run is None:
                run = QLoRA(cfg, resources, cache, spec, tokenizer, rows, val, attempt,
                            folder=store.folder, recipe=recipe, modules=modules, lengths=lengths,
                            verify_initial=previous is None,
                            low_memory=os.getenv("S2S_RECOVER_LOW_MEMORY") == "1")
                run.restore(previous)
            if (run.step != (epoch - 1) * steps or run.scheduler.last_epoch != run.step
                    or (prior and (run.best != prior["best"] or run.stale != prior["stale"]))):
                raise ValueError("Stage checkpoint disagrees with the validated journal")
            verify_rate(run, cfg, recipe.steps)
            run.train_rows, run.attempt = rows, attempt
            run.alignment = Alignment(partners, cache, store.folder, epoch, attempt,
                                      word_loops=True, targeted=recipe.targeted)
            run.telemetry.context = dict(stage="QLoRA96", timeline=["QLoRA96"] * epochs,
                                         epochs=epochs, committed=epoch-1,
                                         patience=recipe.patience, best=prior.get("best"),
                                         previous=prior.get("chrf"), stale=run.stale)
            run.train(epoch)
            scores = run.validate(epoch)
            if (run.step != epoch * steps or scores["train_clips"] != steps * cfg.effective_batch
                    or {k: v["count"] for k, v in scores["domains"].items()} != VAL
                    or not all(math.isfinite(scores[k]) for k in ("train_loss", "val_loss", "chrf", "bleu"))):
                raise ValueError("Invalid QLoRA epoch coverage")
            scores["stage"] = "QLoRA96"
            if not recipe.pilot:
                scores["exposure"] = exposure
            commit(run.save, scores)
        last, path, prior = store.latest()
        if last != epoch or scores != prior:
            raise ValueError("QLoRA checkpoint verification failed")
        run.telemetry.checkpoint(epoch, path, scores["chrf"])
        run.telemetry.summary(epoch, scores)
        queue_cpu_scores(store.folder)
        if run.stale >= recipe.patience:
            return


def worker(recipe, parent_sha):
    """Future supervised worker only. The existing full-run launcher never calls it."""
    os.environ["HF_HUB_OFFLINE"] = "1"
    ref, parent_spec, interface, modules, lengths = verified_parent()
    if ref["sha256"] != parent_sha:
        raise ValueError("Preserved winner changed after verification")
    cfg = Settings(lr=recipe.lr, kernel_profile="fused", preload=True, gpu_lookup=not recipe.cache_rows,
                   resident_blocks=recipe.resident, mtp_mode="off")
    qwen_runtime.activate(cfg.kernel_profile)
    from transformers import AutoTokenizer
    import vision_features as vf

    cache_id = vf.signature()
    cache = FEATURES / cache_id
    vc.verify_training(vc.train_snapshot(), {"training": str(cache)})
    vocab = prepare_vocab()
    spec = specification(recipe, cfg, cache_id, vocab, ref, parent_spec, interface)
    require_decode_audit(recipe, spec)
    signature = config_hash(spec)
    folder = stage_folder(recipe, parent_sha)
    store = EpochStore(folder, signature)
    try:
        with memory_exit(store.journal):
            store.latest()
            vc.write_json(folder / "settings.json", dict(signature=signature, spec=spec))
            resources = Resources()
            resources.cpu_prompt = None
            if (recipe.cpu_preload and recipe.overlap and cfg.preload
                  and os.getenv("S2S_RECOVER_LOW_MEMORY") != "1"):
                # A separate local tokenizer keeps speculative CPU work isolated
                # from alignment offsets and repetition probes on the live one.
                host = Prompt(AutoTokenizer.from_pretrained(vocab, local_files_only=True))
                host.tok = VisualPrefixes(host.tok)
                host.sentence_history_dropout = spec["history_dropout"]
                resources.cpu_prompt = host
            random.seed(cfg.seed)
            torch.manual_seed(cfg.seed)
            tokenizer = AutoTokenizer.from_pretrained(vocab, local_files_only=True)
            train_epochs(store, recipe, cfg, cache, resources, spec, tokenizer, modules, lengths)
    finally:
        store.db.close()


def run_stage(recipe):
    """Explicit post-Base entry point. Never wait for or queue behind another job."""
    from filelock import FileLock
    from train_launch import completed_cache

    completed_cache()
    with FileLock(RUN / "train.lock", timeout=0), FileLock(RUN / "cache.lock", timeout=0):
        parent_sha = verified_parent()[0]["sha256"]
        folder = stage_folder(recipe, parent_sha)
        folder.mkdir(parents=True, exist_ok=True)
        print(f"QLoRA96 | {folder}", flush=True)
        worker(recipe, parent_sha)
