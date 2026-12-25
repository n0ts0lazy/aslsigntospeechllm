"""Time a real pilot update in RAM and discard it. No epoch, checkpoint or test data."""
import argparse
from collections import defaultdict
import gc
import hashlib
import io
import json
import math
import random
import time

from filelock import FileLock
import torch

from benchmark_qwen import trainable_hash
from control import RUN
from download_qwen import REV
from pilot_step import update, keep_activations
from train_data import Prompt, prefetch, read_clip, select
from train_model import load_model
from train_pilot import Settings, Resources, Pilot, fingerprint, learning_rate_factor, microbatches
from train_vocab import VOCAB_DIR, load_map
import qwen_runtime
import validation_cache as vc


class Timer:
    def __init__(self):
        self.events = []

    def mark(self, phase):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.events.append((phase, event))

    def durations(self):
        times = defaultdict(float)
        for (name, start), (_, end) in zip(self.events, self.events[1:]):
            times[name] += start.elapsed_time(end)
        return dict(times)


def verify_restore(model, initial, optimizer, scheduler, resources, cfg, cache_id):
    """Exercise the trainer's serializer on real CUDA state entirely in RAM."""
    state = Pilot.__new__(Pilot)  # The constructor would allocate a second decoder and open telemetry.
    state.model, state.optim, state.scheduler = model, optimizer, scheduler
    state.resources = resources
    _, state.spec = fingerprint(cfg, cache_id, VOCAB_DIR)
    state.sampler = random.Random(cfg.seed)
    state.sampler.random()
    state.step, state.best, state.stale = 1, 0., 0

    def snapshot():
        sha = hashlib.sha256()
        for i, slots in sorted(optimizer.state_dict()["state"].items()):
            for name, value in sorted(slots.items()):
                sha.update(f"{i}.{name}.{value.dtype}.{value.shape}".encode())
                sha.update(value.cpu().contiguous().numpy().tobytes())
        return dict(parameters=trainable_hash(model), moments=sha.hexdigest(),
                    optimizer=optimizer.state_dict()["param_groups"], scheduler=scheduler.state_dict(),
                    sampler=state.sampler.getstate(), python=random.getstate(),
                    cpu=torch.get_rng_state().tolist(), cuda=torch.cuda.get_rng_state().tolist(),
                    step=state.step, best=state.best, stale=state.stale)

    expected = snapshot()
    with io.BytesIO() as memory:
        state.save(memory)
        optimizer.state.clear()
        optimizer.param_groups[0]["lr"] = 0.
        scheduler.last_epoch = -1
        state.step, state.best, state.stale = 0, -math.inf, 9
        state.sampler.random()
        random.random()
        torch.manual_seed(1)
        model.restore_trainable(initial)
        memory.seek(0)
        state.restore(memory)
    actual = snapshot()
    if actual != expected:
        raise RuntimeError(f"Restore mismatch: {[k for k in actual if actual[k] != expected[k]]}")
    return sorted(actual)


@torch.no_grad()
def audit(model, initial):
    norms = defaultdict(list)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            if p.grad is not None:
                raise RuntimeError(f"Unexpected frozen gradient at {name}")
            continue
        if p.grad is None:
            raise RuntimeError(f"Disconnected gradient at {name}")
        group = "lora" if name.startswith("decoder.") else name.split(".")[0]
        norms[group].append((p.grad.norm().item(), (p.cpu()-initial[name]).norm().item()))
    result = {}
    for key in ("spatial", "temporal", "lora"):
        grad = math.hypot(*(g for g, _ in norms[key]))
        change = math.hypot(*(d for _, d in norms[key]))
        if not (0 < grad < math.inf and 0 < change < math.inf):
            raise FloatingPointError(f"Invalid {key} gradient or parameter update")
        result[key] = dict(gradient=grad, change=change)
    return result


def run(profile, trials, sample="first"):
    qwen_runtime.activate(profile)
    import vision_features as vf
    from transformers import AutoTokenizer
    cfg = Settings()
    root = vf.OUT / vf.signature()
    vc.verify_training(vc.train_snapshot(), {"training": str(root)})
    resources = Resources()
    all_rows = select("train", cfg.seed)
    random.Random(cfg.seed).shuffle(all_rows)
    rows = all_rows[:cfg.effective_batch]
    if sample in ("mixed", "recovery", "tuned"):
        import itertools
        longest = json.loads((RUN / "preflight/pilot_inputs.json").read_text())["train"]["longest"]
        rows = [next(r for r in all_rows if r.index == longest["index"] and r.task == longest["task"])]
        for source in ("openasl", "asl-citizen", "ms-asl", "wlasl", "asl-alphabet"):
            rows.extend(itertools.islice((r for r in all_rows if r.source == source), 3))
        rows.append(next(r for r in all_rows if r.source == "how2sign" and r not in rows))
        if len(rows) != cfg.effective_batch:
            raise RuntimeError("Unexpected cross-source sample size")
    prompt = Prompt(AutoTokenizer.from_pretrained(VOCAB_DIR, local_files_only=True))
    torch.manual_seed(cfg.seed)
    model = load_model(load_map(), guard=resources.check)
    calls = qwen_runtime.configure_decoder(profile)
    if sample != "recovery":
        qwen_runtime.use_gpu_lookup(model, resources)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    if not all(p.is_cuda for p in model.parameters()
               if sample != "recovery" or p is not model.decoder.embed_tokens.weight):
        raise RuntimeError("GPU parameters required")
    initial = model.trainable_state()
    start_hash = trainable_hash(model)
    seed = torch.cuda.get_rng_state()
    report = dict(profile=profile, revision=REV, cache=root.name, initial=start_hash, seed=cfg.seed,
                  examples=len(rows), offsets=[(r.task, r.index) for r in rows],
                  gpu=torch.cuda.get_device_name(), attempts=[], conv_calls=calls)
    folder = RUN / "preflight"
    folder.mkdir(exist_ok=True, parents=True)
    tag = "_resident" if any(name.startswith("keep") for name in trials) else ""
    if sample != "first":
        tag = "_" + sample
    path = folder / f"update_{profile}{tag}.json"
    upload = torch.cuda.Stream() if profile == "fused" and sample != "recovery" else None
    print("Loaded", profile, start_hash, resources.sample(), flush=True)
    for name in trials:
        fused = name == "fused"
        keep = int(name[4:]) if name.startswith("keep") else 0
        keep_activations(model, keep)
        torch.cuda.set_rng_state(seed)
        optimizer = torch.optim.AdamW(params, lr=cfg.lr, fused=True if fused else None)
        steps = math.ceil(len(all_rows)/cfg.effective_batch)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda i: learning_rate_factor(i, steps, cfg.warmup))
        timer = Timer()
        sizes = []
        def stream():
            window = tuple(prefetch(rows, lambda row: read_clip(root, row), cfg.readers, resources.depth))
            maximum = 1 if name == "single" or sample == "recovery" else cfg.max_microbatch
            free = resources.free if name == "legacy" else resources.batch_free
            for group in microbatches(window, maximum, free, first=True):
                sizes.append(len(group))
                yield group
        resources.check()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        timer.mark("input")
        try:
            loss, count, norm = update(model, optimizer, scheduler, stream(), prompt, resources,
                                       upload, cfg.grad_clip, fused=fused, mark=timer.mark)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            result = dict(name=name, seconds=elapsed, clips_s=len(rows)/elapsed,
                          targets=count, loss=loss, norm=norm.item(), batch_sizes=sizes,
                          stage_ms=timer.durations(), hardware=resources.sample(),
                          allocated_gib=torch.cuda.max_memory_allocated()/2**30, resident_blocks=keep)
            result["groups"] = audit(model, initial)
            if name == trials[-1] and sample in ("recovery", "tuned"):
                result["recovered"] = verify_restore(model, initial, optimizer, scheduler, resources, cfg, root.name)
        finally:
            optimizer.zero_grad(set_to_none=True)
            model.restore_trainable(initial)
            del optimizer, scheduler
        if trainable_hash(model) != start_hash:
            raise RuntimeError("Failed to restore initial state")
        result["restored"] = True
        report["attempts"].append(result)
        vc.write_json(path, report)
        print(name, elapsed, result["stage_ms"], loss, result["allocated_gib"], flush=True)
        gc.collect()


def main(profile, trials, sample="first"):
    with FileLock(RUN / "cache.lock", timeout=0), FileLock(RUN / "train.lock", timeout=0):
        run(profile, trials, sample)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("reference", "fused"))
    parser.add_argument("--trials", nargs="+", default=["warmup", "original", "fused"])
    parser.add_argument("--sample", choices=("first", "mixed", "recovery", "tuned"), default="first")
    args = parser.parse_args()
    main(args.profile, args.trials, args.sample)
