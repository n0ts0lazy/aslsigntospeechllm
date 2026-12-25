"""Isolate vision batch size, preprocessing and spatial attention on the 32 pilot fixtures."""
import argparse
from dataclasses import replace
import gc
import json

from filelock import FileLock
from safetensors import safe_open
import torch

from cache_attention import batch_spatial_attention
from control import RUN
from download_qwen import DEST, REV
from train_data import BLOCK, Prompt, read_clip, select
from train_model import load_model
from train_pilot import Resources, Settings, transfer
from train_vocab import VOCAB_DIR, load_map
import validation_cache as vc
from verify_pilot_logits import differences, project
from verify_pilot_parity import fixtures
import vision_features as vf


def neighbors(rows):
    """Only the original four training inputs for each selected position."""
    groups = {}
    if any(r.split != "train" for r in rows):
        raise ValueError("Expected training rows")
    for task in sorted({r.task for r in rows}):
        wanted = {r.index // 4 for r in rows if r.task == task}
        for i, item in enumerate(vf.rows(task)):
            if i // 4 in wanted:
                groups.setdefault((task, i // 4), []).append(item)
    return groups


def slice_group(values, grids, slot):
    sizes = [t*h*w//4 for t,h,w in grids]
    return values.split(sizes)[slot].clone()


@torch.inference_mode()
def replay(rows, root, resources):
    visual = vf.load_vision()
    original = [b.attn.forward for b in visual.blocks]
    processor = vf.Qwen3VLVideoProcessor.from_pretrained(DEST, local_files_only=True)
    groups = neighbors(rows)
    results, replayed = [], []
    for row in rows:
        resources.check()
        group = groups[row.task, row.index // 4]
        slot = row.index % 4
        if group[slot][1]["sha256"] != row.record["sha256"]:
            raise ValueError("Training batch offset changed")
        decoded = [vf.decode(item) for item in group]
        with safe_open(root / row.shard, framework="pt", device="cpu") as shard:
            shared = json.loads(shard.metadata()["rows"])[row.index % BLOCK]
        if shared[5:] != list(decoded[slot][1:]):
            raise ValueError("Timeline differs from source")
        saved = read_clip(root, row).features
        one = [decoded[slot]]
        for block, forward in zip(visual.blocks, original, strict=True):
            block.attn.forward = forward
        cpu, _ = vf.encode(visual, processor, one, gpu_processor=False)
        single, _ = vf.encode(visual, processor, one, gpu_processor=True)
        full = slice_group(*vf.encode(visual, processor, decoded, gpu_processor=True), slot)
        batch_spatial_attention(visual)
        optimized, _ = vf.encode(visual, processor, one, gpu_processor=True)
        rebuilt = slice_group(*vf.encode(visual, processor, decoded, gpu_processor=True), slot)
        pairs = {"preprocessing": (cpu, single), "attention_single": (single, optimized),
                 "attention_group": (full, rebuilt), "batch_native": (single, full),
                 "batch_optimized": (optimized, rebuilt), "cache_replay": (saved, rebuilt),
                 "cache_native_single": (saved, cpu)}
        diffs = {k: differences(a, b) for k, (a, b) in pairs.items()}
        diffs["cache_replay"]["bitwise"] = torch.equal(saved.view(torch.int16), rebuilt.view(torch.int16))
        results.append(dict(source=row.source, offset=row.index, batch=len(group), metrics=diffs))
        replayed.append(rebuilt)
        print(f"{len(results)}/{len(rows)} | {row.source} | Differences in "
              f"{[k for k, d in diffs.items() if not d['exact']]}", flush=True)
    return results, replayed


def summary(results):
    return {k: sum(r["metrics"][k]["exact"] for r in results) for k in results[0]["metrics"]}


@torch.inference_mode()
def isolation(rows, root, resources):
    """Replace each neighbor with blank frames, preserving the complete batch shape."""
    import numpy as np
    visual = vf.load_vision()
    batch_spatial_attention(visual)
    processor = vf.Qwen3VLVideoProcessor.from_pretrained(DEST, local_files_only=True)

    def blank(t):
        return (np.zeros((2*t, vf.SIZE, vf.SIZE, 3), dtype=np.uint8), [], [])

    results = []
    for row in rows:
        resources.check()
        start = row.index % BLOCK // 4 * 4
        slot = row.index % 4
        with safe_open(root / row.shard, framework="pt", device="cpu") as shard:
            meta = json.loads(shard.metadata()["rows"])[start:start+4]
        clip = read_clip(root, row)
        target = vf.decode((row.task, row.record))
        group = [blank(item[4][0]) for item in meta]
        group[slot] = target

        def matches(batch, position):
            values, grids = vf.encode(visual, processor, batch, gpu_processor=True)
            fresh = slice_group(values, grids, position)
            return torch.equal(fresh.view(torch.int16), clip.features.view(torch.int16))

        same = matches(group, slot)
        first = matches([target, *group[:slot], *group[slot+1:]], 0)
        uniform = matches([target] + [blank(clip.grid[0]) for _ in range(3)], 0)
        results.append(dict(source=row.source, offset=row.index, slot=slot, blank_neighbors=same,
                            target_first=first, uniform_length=uniform))
    counts = {k: sum(r[k] for r in results) for k in ("blank_neighbors", "target_first", "uniform_length")}
    folder = RUN / "preflight"
    folder.mkdir(parents=True, exist_ok=True)
    vc.write_json(folder / "gpu_isolation.json", dict(revision=REV, cache=root.name,
                  fixtures=results, exact_counts=counts, hardware=resources.sample()))
    print(counts, flush=True)
    if counts["blank_neighbors"] != len(rows):
        raise SystemExit("Other clips affected a selected feature at fixed shape")


@torch.inference_mode()
def decoder_checks(model, prompt, rows, root, pilot, resources, report, replayed):
    for row, fresh, record in zip(rows, replayed, report["fixtures"], strict=True):
        resources.check()
        cached = read_clip(root, row)
        a, t = project(model, prompt, cached)
        resources.check()
        b, u = project(model, prompt, replace(cached, features=fresh))
        if not torch.equal(t, u):
            raise ValueError("Targets changed")
        record["targets"] = t.numel()
        record["metrics"]["replay_logits"] = differences(a, b, top1=True)
    report["exact_counts"] = summary(report["fixtures"])
    print(report["exact_counts"], flush=True)
    # Exercise the joint path on the longest audited training input without updating it.
    info = json.loads((RUN / "preflight" / "pilot_inputs.json").read_bytes())
    if info["signatures"]["train"] != root.name:
        raise ValueError("Pilot input report is stale")
    longest = info["train"]["longest"]
    row, = [r for r in pilot if r.index == longest["index"] and r.task == longest["task"]]
    clip = read_clip(root, row)
    resources.check()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        batch = transfer(prompt.batch([clip]))
        if batch["input_ids"].shape[1] != longest["sequence"]:
            raise ValueError("Unexpected sequence length")
        scores, targets = model.target_logits(**batch)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Non-finite joint model scores")
        del batch, scores
        resources.check()
        generated = model.generate(**transfer(prompt.batch([clip], with_target=False)),
                                   eos_token_id=prompt.stops, max_new_tokens=8, guard=resources.check)
    resources.check()
    report["joint_forward"] = dict(offset=row.index, length=longest["sequence"],
                                   targets=targets.numel(), generated=len(generated),
                                   finite=True, gradients_enabled=torch.is_grad_enabled())
    report["hardware"] = resources.sample()
    print(report["joint_forward"], report["hardware"], flush=True)


def run(isolation_only=False):
    from transformers import AutoTokenizer
    resources = Resources()
    root = vf.OUT / vf.signature()
    vc.verify_training(vc.train_snapshot(), {"training": str(root)})
    seed = Settings().seed
    torch.manual_seed(seed)
    pilot = select("train", seed)
    rows = fixtures(pilot)
    if isolation_only:
        return isolation(rows, root, resources)
    report = dict(revision=REV, cache=root.name, seed=seed)
    results, replayed = replay(rows, root, resources)
    report.update(fixtures=results, exact_counts=summary(results), vision_memory=resources.sample())
    folder = RUN / "preflight"
    folder.mkdir(exist_ok=True, parents=True)
    vc.write_json(folder / "gpu_replay.json", report)
    print(report["exact_counts"], flush=True)
    if not all(r["metrics"]["cache_replay"]["bitwise"] for r in results):
        raise SystemExit("Batched BF16 source replay failed")
    gc.collect()
    torch.cuda.empty_cache()
    resources.check()
    prompt = Prompt(AutoTokenizer.from_pretrained(VOCAB_DIR, local_files_only=True))
    model = load_model(load_map(), guard=resources.check).eval().requires_grad_(False)
    decoder_checks(model, prompt, rows, root, pilot, resources, report, replayed)
    vc.write_json(folder / "gpu_replay.json", report)
    if report["exact_counts"]["replay_logits"] != len(rows):
        raise SystemExit("Batched BF16 logit replay failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--isolation", action="store_true", help="Check only the neighboring clip controls")
    args = parser.parse_args()
    with FileLock(RUN / "cache.lock", timeout=0), FileLock(RUN / "train.lock", timeout=0):
        run(isolation_only=args.isolation)
