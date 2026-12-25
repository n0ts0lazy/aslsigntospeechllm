"""Joint training after pilot review, one durable commit per validated epoch."""

import hashlib
import json
import math
import os
import random
from dataclasses import asdict

import torch

import qwen_runtime
import validation_cache as vc
from control import ROOT, RUN
from epochs import EpochStore, digest
from full_data import COUNTS, SCHEDULE, VAL, Curriculum, Plan, Validation, population, sample
from review_pilot import RESULT, verified_bundle
from storage_paths import FEATURES, SELECTION
from train_data import PREFETCH_CLIPS
from train_pilot import Pilot, Resources, Settings, fingerprint, learning_rate_factor, memory_exit
from train_vocab import prepare_vocab

FOLDER = RUN / "full"
RETRY_FILES = ("train_full.py", "full_data.py", "train_data.py", "train_model.py",
               "train_pilot.py", "qwen_runtime.py", "pilot_preload.py")
ALIGNMENT_FILES = ("train_full.py", "train_pilot.py", "pilot_preload.py", "pilot_step.py")
LOADER_FILES = ("train_full.py", "train_pilot.py", "train_data.py", "pilot_preload.py")
PAIRING_FILES = ("train_full.py", "video_alignment.py")
PAIRING_POLICY = "first_selected_clip_per_row_per_update"
LOADER_POLICY = dict(cpu_lookahead=PREFETCH_CLIPS, upload_lookahead=1, pool_lifetime="worker",
                     validation_feature_reuse=True, window_wait_timing=True)


def checked_review():
    path, checksum, signature, scores = verified_bundle()
    report = json.loads(RESULT.read_bytes())
    if not (
        report["passed"]
        and report["checkpoint"] == path.name
        and report["sha256"] == checksum
        and report["signature"] == signature
        and report["metrics"] == scores
    ):
        raise ValueError("Pilot review does not match its validated checkpoint")
    return report


def settings(plan, *, folder=FOLDER):
    return Settings(
        seed=plan.seed,
        kernel_profile="fused",
        preload=True,
        gpu_lookup=True,
        resident_blocks=16 if (folder / "grounding/parent.json").is_file() else 8,
        mtp_mode="off",
    )


def config_hash(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()



def foundation_spec(spec, folder):
    """Only the phase controller, sampler routing and journal compatibility may differ."""
    archive = folder / "foundation"
    parent = spec["parent"]
    saved = json.loads((archive / "settings.json").read_bytes())
    previous = {k: v for k, v in spec.items() if k not in ("parent", "early_stopping")}
    previous["files"] = dict(spec["files"])
    for name in ("train_full.py", "full_data.py", "epochs.py"):
        previous["files"][name] = digest(archive / name)
    if (parent["epoch"] != SCHEDULE[0][1] or saved["signature"] != parent["signature"]
            or config_hash(saved["spec"]) != parent["signature"]
            or config_hash(previous) != parent["signature"]):
        raise ValueError("Foundation checkpoint and continuation settings are incompatible")
    return previous


def continuation_spec(spec, folder):
    """Reconstruct the signed source spec, including the original tuple schedule."""
    if "pairing" in spec:
        archive = folder / "pairing12"
        parent = spec["parent"]
        saved = json.loads((archive / "settings.json").read_bytes())
        previous = {k: v for k, v in spec.items() if k != "pairing"}
        previous["parent"] = parent["parent"]
        previous["files"] = dict(spec["files"])
        for name in PAIRING_FILES:
            previous["files"][name] = digest(archive / name)
        if (parent["epoch"] != 12 or "loader" not in previous
                or spec["pairing"] != PAIRING_POLICY
                or saved["signature"] != parent["signature"]
                or config_hash(saved["spec"]) != parent["signature"]
                or config_hash(previous) != parent["signature"]):
            raise ValueError("Pairing continuation differs from the verified epoch 12 configuration")
        continuation_spec(previous, folder)
        return previous
    if "loader" in spec:
        archive = folder / "loader64"
        parent = spec["parent"]
        saved = json.loads((archive / "settings.json").read_bytes())
        previous = {k: v for k, v in spec.items() if k != "loader"}
        previous["parent"] = parent["parent"]
        previous["files"] = dict(spec["files"])
        for name in LOADER_FILES:
            previous["files"][name] = digest(archive / name)
        if (parent["epoch"] != 10 or "word_loops" not in previous
                or spec["loader"] != LOADER_POLICY
                or saved["signature"] != parent["signature"]
                or config_hash(saved["spec"]) != parent["signature"]
                or config_hash(previous) != parent["signature"]):
            raise ValueError("Loader continuation differs from the verified epoch 10 configuration")
        continuation_spec(previous, folder)
        return previous
    if "word_loops" in spec:
        from grounding import WORD_LOOPS
        archive = folder / "word_loops"
        parent = spec["parent"]
        saved = json.loads((archive / "settings.json").read_bytes())
        previous = {k: v for k, v in spec.items() if k != "word_loops"}
        previous["parent"] = parent["parent"]
        previous["files"] = dict(spec["files"])
        for name in ("train_full.py", "grounding.py"):
            previous["files"][name] = digest(archive / name)
        if (parent["epoch"] != SCHEDULE[0][1] or parent["parent"]["epoch"] != 3
                or spec["word_loops"] != WORD_LOOPS or "grounding" not in previous
                or saved["signature"] != parent["signature"]
                or config_hash(saved["spec"]) != parent["signature"]
                or config_hash(previous) != parent["signature"]):
            raise ValueError("Repetition continuation differs from the signed epoch 6 configuration")
        continuation_spec(previous, folder)
        return previous
    if "grounding" in spec:
        parent = spec["parent"]
        archive = folder / "foundation"
        saved = json.loads((archive / "settings.json").read_bytes())
        previous = saved["spec"]
        if (parent["epoch"] != 3 or parent["signature"] != saved["signature"]
                or config_hash(previous) != parent["signature"]):
            raise ValueError("Unverified epoch 3 source")
        # Only the training implementation, retained activations, patience and
        # auxiliary objectives may change. Model, data and LR schedule stay fixed.
        for name, value in previous["files"].items():
            if name.endswith(".py") and digest(archive / name) != value:
                raise ValueError(f"Original implementation changed: {name}")
            if not name.endswith(".py") and spec["files"][name] != value:
                raise ValueError(f"Changed continuation input: {name}")
        expected = dict(previous, files=spec["files"],
                        settings=dict(previous["settings"], resident_blocks=spec["settings"]["resident_blocks"]),
                        plan=dict(previous["plan"], patience=5))
        current = {k: v for k, v in spec.items() if k not in
                   ("grounding", "alignment", "parent", "early_stopping", "retry_policy")}
        if config_hash(current) != config_hash(expected):
            raise ValueError("Changed model, data, quotas or optimizer schedule")
        return dict(previous, schedule=SCHEDULE)
    if "alignment" in spec:
        archive = folder / "alignment"
        parent = spec["parent"]
        saved = json.loads((archive / "settings.json").read_bytes())
        previous = {k: v for k, v in spec.items() if k != "alignment"}
        previous["parent"] = parent["parent"]
        previous["files"] = dict(spec["files"])
        previous["files"].pop("video_alignment.py")
        previous["files"].pop("sentences_train.jsonl")
        for name in ALIGNMENT_FILES:
            previous["files"][name] = digest(archive / name)
        if (parent["epoch"] != 8 or parent["parent"]["epoch"] != 7
                or saved["signature"] != parent["signature"]
                or config_hash(saved["spec"]) != parent["signature"]
                or config_hash(previous) != parent["signature"]):
            raise ValueError("Alignment settings do not match the epoch 8 checkpoint")
        return previous
    if "retry_policy" not in spec:
        return foundation_spec(spec, folder)
    archive = folder / "retry"
    parent = spec["parent"]
    saved = json.loads((archive / "settings.json").read_bytes())
    previous = {k: v for k, v in spec.items() if k != "retry_policy"}
    previous["parent"] = parent["parent"]
    previous["plan"] = dict(spec["plan"], patience=3)
    previous["files"] = dict(spec["files"])
    for name in RETRY_FILES:
        previous["files"][name] = digest(archive / name)
    if (parent["epoch"] != 7 or parent["parent"]["epoch"] != SCHEDULE[0][1]
            or saved["signature"] != parent["signature"]
            or config_hash(saved["spec"]) != parent["signature"]
            or config_hash(previous) != parent["signature"]):
        raise ValueError("Translation retry and checkpoint settings are incompatible")
    return previous


def specification(cfg, plan, cache_id, vocab, review, *, folder=FOLDER):
    _, spec = fingerprint(cfg, cache_id, vocab)
    files = [ROOT / "full_data.py", ROOT / "train_full.py", SELECTION / "words_val.jsonl"]
    spec["files"].update({f.name: digest(f) for f in files})
    spec.update(
        plan=asdict(plan),
        schedule=SCHEDULE,
        training=COUNTS,
        validation=VAL,
        pilot_sha256=review["sha256"],
        initial=review["metrics"]["initial"],
        early_stopping="per_phase_chrf",
    )
    boundary = folder / "grounding" / "parent.json"
    if boundary.is_file():
        from grounding import CORRECTION
        from video_alignment import POLICY
        spec.update(parent=json.loads(boundary.read_bytes()), grounding=dict(CORRECTION),
                    alignment=dict(POLICY, objective="distinctive_mean_nll_v1"),
                    retry_policy=dict(sentence_history_dropout=0.10))
        for path in (ROOT / "video_alignment.py", ROOT / "grounding.py",
                     ROOT / "grounding_panel.py", SELECTION / "sentences_train.jsonl"):
            spec["files"][path.name] = digest(path)
        words = folder / "word_loops" / "parent.json"
        if words.is_file():
            from grounding import WORD_LOOPS
            parent = json.loads(words.read_bytes())
            if parent["parent"] != spec["parent"]:
                raise ValueError("Unexpected Foundation ancestry")
            spec.update(parent=parent, word_loops=dict(WORD_LOOPS))
        loader = folder / "loader64" / "parent.json"
        if loader.is_file():
            parent = json.loads(loader.read_bytes())
            if parent["parent"] != spec["parent"]:
                raise ValueError("Unexpected epoch 10 ancestry")
            spec.update(parent=parent, loader=dict(LOADER_POLICY))
        pairing = folder / "pairing12" / "parent.json"
        if pairing.is_file():
            parent = json.loads(pairing.read_bytes())
            if parent["parent"] != spec["parent"]:
                raise ValueError("Unexpected epoch 12 ancestry")
            spec.update(parent=parent, pairing=PAIRING_POLICY)
        continuation_spec(spec, folder)
        return config_hash(spec), spec
    parent = folder / "retry" / "parent.json"
    if parent.is_file():
        spec["retry_policy"] = dict(sentence_history_dropout=0.10)
    else:
        parent = folder / "foundation" / "parent.json"
    if parent.is_file():
        spec["parent"] = json.loads(parent.read_bytes())
    alignment = folder / "alignment" / "parent.json"
    if alignment.is_file():
        from video_alignment import POLICY
        boundary = json.loads(alignment.read_bytes())
        if boundary["parent"] != spec["parent"]:
            raise ValueError("Epoch 8 ancestry changed")
        spec["parent"] = boundary
        spec["alignment"] = dict(POLICY)
        for path in (ROOT / "video_alignment.py", SELECTION / "sentences_train.jsonl"):
            spec["files"][path.name] = digest(path)
    if "parent" in spec:
        continuation_spec(spec, folder)
    return config_hash(spec), spec


def recover_curriculum(store, plan, last):
    curriculum = Curriculum(plan)
    for epoch, encoded in store.db.execute(
        "SELECT epoch,metrics FROM epochs WHERE epoch<=? ORDER BY epoch", (last,)
    ):
        scores = json.loads(encoded)
        phase = curriculum.record(epoch, scores["stage"], scores["chrf"])
        if phase["stale"] != scores["stale"] or scores.get("phase_best", phase["phase_best"]) != phase["phase_best"]:
            raise ValueError("Inconsistent phase history")
    if curriculum.done != last:
        raise ValueError("Missing validated epochs")
    return curriculum


def verify_rate(run, cfg, total):
    expected = cfg.lr * learning_rate_factor(run.step, total, cfg.warmup)
    rates = [g["lr"] for g in run.optim.param_groups] + run.scheduler.get_last_lr()
    if any(not math.isclose(lr, expected, rel_tol=1e-12) for lr in rates):
        raise RuntimeError("Restored learning rate disagrees with the original schedule")
    return expected


def check_scores(scores, plan):
    if (
        scores["train_clips"] != plan.draws
        or {k: v["count"] for k, v in scores["domains"].items()} != VAL
        or any(not math.isfinite(scores[k]) for k in ("train_loss", "val_loss", "bleu", "chrf"))
    ):
        raise ValueError("Invalid training or validation coverage")


def train_epochs(store, plan, cfg, resources, cache, spec, tokenizer, low_memory):
    from benchmark_qwen import trainable_hash

    last, _, prior = store.latest()
    curriculum = recover_curriculum(store, plan, last)
    if curriculum.complete:
        print("Full run is already complete.", flush=True)
        return
    print(f"Persistent I/O | {cfg.readers} readers | up to {PREFETCH_CLIPS} CPU clips ahead | "
          f"CUDA lookahead {int(cfg.preload and not low_memory)}", flush=True)
    pools, validation = population()
    partners = None
    if "alignment" in spec:
        from video_alignment import Alignment, Partners
        alignment_class = Alignment
        if "grounding" in spec:
            from grounding import GroundedAlignment
            alignment_class = GroundedAlignment
            print("Grounding correction |", spec["grounding"], flush=True)
        partners = Partners(pools, spec["alignment"])
        print(f"Training-only video alignment | {spec['alignment']}", flush=True)
    root = vc.validated_folder(cache)
    val = Validation(root, validation, cfg.readers, resources)
    steps_per_epoch = math.ceil(plan.draws / cfg.effective_batch)
    total = steps_per_epoch * plan.epochs
    run = None
    while True:
        with store.epoch() as (epoch, previous, commit):
            if epoch != last + 1:
                raise RuntimeError("Latest valid epoch changed. Reload the worker.")
            stage, rows, exposure = sample(pools, plan, epoch, slots=curriculum.slots)
            attempt = store.db.execute(
                "SELECT COUNT(*) FROM log WHERE event='epoch_started' AND detail=?", (str(epoch),)
            ).fetchone()[0]
            print(
                f"{stage} | epoch {epoch}/{plan.epochs} | attempt {attempt} | "
                f"{len(rows)} training | {len(val)} validation | low memory {low_memory}",
                flush=True,
            )
            if run is None:
                at_boundary = store.parent and last == store.parent["epoch"]
                restore_spec = continuation_spec(spec, store.folder) if at_boundary else spec
                run = Pilot(
                    cfg,
                    resources,
                    cache,
                    restore_spec,
                    tokenizer,
                    rows,
                    val,
                    attempt,
                    low_memory=low_memory,
                    folder=FOLDER,
                    total_steps=total,
                )
                if trainable_hash(run.model) != spec["initial"]:
                    raise RuntimeError("Unverified model initialization")
                run.restore(previous)
                run.spec = spec
                if "retry_policy" in spec:
                    rate = spec["retry_policy"]["sentence_history_dropout"]
                    run.prompt.sentence_history_dropout = rate
                    print(f"Sentence history dropout {rate:.0%} | training only", flush=True)
                if last and (run.stale != prior["stale"] or run.best != prior["best"]):
                    raise RuntimeError("Checkpoint disagrees with validated score history")
                print(f"Restored {previous or 'seed 42, fresh optimizer'}", flush=True)
            if run.step != steps_per_epoch * last or run.scheduler.last_epoch != run.step:
                raise RuntimeError("Unaligned step and scheduler")
            rate = verify_rate(run, cfg, total)
            run.stale = curriculum.stale
            print(f"Step {run.step}/{total} | LR {rate:.12g} | {stage} patience "
                  f"{run.stale}/{plan.patience} | phase best {curriculum.best}", flush=True)
            run.train_rows, run.attempt = rows, attempt
            if partners is not None:
                options = {"word_loops": True} if "word_loops" in spec else {}
                run.alignment = alignment_class(partners, cache, store.folder, epoch, attempt, **options)
                if options:
                    print("Combined training repetition detector |", spec["word_loops"], flush=True)
            run.telemetry.context = dict(
                stage=stage,
                epochs=len(curriculum.slots),
                timeline=curriculum.timeline,
                phase_best=curriculum.best,
                patience=plan.patience,
                best=None if last == 0 else run.best,
                stale=run.stale,
                previous=prior.get("chrf"),
                committed=last,
            )
            run.train(epoch)
            scores = run.validate(epoch)
            check_scores(scores, plan)
            # Pilot tracks the global best. Its patience counter is local to this phase.
            scores.update(curriculum.record(epoch, stage, scores["chrf"]))
            run.stale = scores["stale"]
            run.telemetry.context.update(phase_best=scores["phase_best"], timeline=curriculum.timeline,
                                         epochs=len(curriculum.slots))
            scores.update(stage=stage, exposure=exposure)
            if run.step != steps_per_epoch * epoch:
                raise RuntimeError("Incomplete optimizer updates")
            commit(run.save, scores)
        last, path, prior = store.latest()
        if last != epoch or prior != scores:
            raise RuntimeError("Validated checkpoint verification failed")
        run.telemetry.checkpoint(epoch, path, scores["chrf"])
        run.telemetry.summary(epoch, scores)
        print(json.dumps(scores), flush=True)
        if curriculum.complete:
            print("Stopping after validated epoch", epoch, "| best chrF", run.best, flush=True)
            return


def worker():
    plan = Plan()
    cfg = settings(plan)
    qwen_runtime.activate(cfg.kernel_profile)
    from transformers import AutoTokenizer

    import vision_features as vf

    cache_id = vf.signature()
    cache = FEATURES / cache_id
    vc.verify_training(vc.train_snapshot(), {"training": str(cache)})
    vocab = prepare_vocab()
    signature, spec = specification(cfg, plan, cache_id, vocab, checked_review())
    store = EpochStore(FOLDER, signature, parent=spec.get("parent"))
    try:
        with memory_exit(store.journal):
            store.latest()  # Reject incompatible or missing state before publishing new settings.
            resources = Resources()
            random.seed(cfg.seed)
            torch.manual_seed(cfg.seed)
            tokenizer = AutoTokenizer.from_pretrained(vocab, local_files_only=True)
            vc.write_json(FOLDER / "settings.json", dict(signature=signature, spec=spec))
            train_epochs(
                store,
                plan,
                cfg,
                resources,
                cache,
                spec,
                tokenizer,
                os.getenv("S2S_RECOVER_LOW_MEMORY") == "1",
            )
    finally:
        store.db.close()
