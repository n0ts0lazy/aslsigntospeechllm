"""Compare inference-only Qwen paths on the same real training inputs."""
import argparse
from collections import Counter
import hashlib
import json
import statistics
import time
import itertools
import random

from filelock import FileLock
import torch

from control import RUN
from download_qwen import REV
from train_data import Prompt, prefetch, read_clip, select
from train_model import load_model
from train_pilot import Resources, Settings, microbatches, transfer
from train_vocab import VOCAB_DIR, load_map
import validation_cache as vc
from verify_pilot_parity import fixtures
import qwen_runtime


def trainable_hash(model):
    digest = hashlib.sha256()
    for name, t in sorted(model.trainable_state().items()):
        digest.update(name.encode())
        digest.update(t.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def read_batches(rows, root, prompt, resources, workers):
    clips = prefetch(rows, lambda row: read_clip(root, row), workers, resources.depth)
    for clip in clips:
        yield transfer(prompt.batch([clip]))


@torch.inference_mode()
def timed(model, batches, resources, capture):
    torch.cuda.synchronize()
    start = time.perf_counter()
    ids, losses = [], []
    count = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for batch in batches:
            resources.check()
            logits, targets = model.target_logits(**batch)
            if capture:
                ids.append(logits[:, :model.text_rows].argmax(-1))
                losses.append(torch.nn.functional.cross_entropy(logits.float(), targets, reduction="none"))
            count += targets.numel()
            del logits
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    result = dict(seconds=elapsed, targets=count)
    if capture:
        losses = torch.cat(losses)
        if not torch.isfinite(losses).all():
            raise FloatingPointError("Nonfinite scores")
        result.update(ids=torch.cat(ids).tolist(), nll=losses.mean().item())
    return result


@torch.inference_mode()
def generate(model, prompt, clip, resources):
    batch = transfer(prompt.batch([clip], with_target=False))
    torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        ids = model.generate(**batch, eos_token_id=prompt.stops, max_new_tokens=8, guard=resources.check)
    torch.cuda.synchronize()
    return dict(seconds=time.perf_counter()-start, ids=ids)


def run(name, repeat=3):
    profile = {"pipeline": "fused", "gpu_fast": "fused", "gpu_reference": "reference",
               "pilot_reference": "reference", "pilot_fast": "fused"}.get(name, name)
    qwen_runtime.activate(profile)
    from transformers import AutoTokenizer
    import vision_features as vf

    cfg = Settings()
    resources = Resources()
    root = vf.OUT / vf.signature()
    vc.verify_training(vc.train_snapshot(), {"training": str(root)})
    pilot = select("train", cfg.seed)
    rows = fixtures(pilot)
    info = json.loads((RUN / "preflight" / "pilot_inputs.json").read_bytes())
    longest = info["train"]["longest"]
    long_row, = [r for r in pilot if r.index == longest["index"] and r.task == longest["task"]]
    clip = read_clip(root, long_row)
    prompt = Prompt(AutoTokenizer.from_pretrained(VOCAB_DIR, local_files_only=True))
    torch.manual_seed(cfg.seed)
    start = time.perf_counter()
    model = load_model(load_map(), guard=resources.check).eval()
    if not model.head.weight.is_cuda or any(p.device.type != "cuda" for p in model.spatial.parameters()):
        raise RuntimeError("CUDA forward required")
    conv = qwen_runtime.configure_decoder(profile)
    initial = trainable_hash(model)
    report = dict(name=name, revision=REV, seed=cfg.seed, cache=root.name, adapters=initial,
                  sources=Counter(r.source for r in rows), samples=len(rows),
                  load_s=time.perf_counter()-start, torch=torch.__version__,
                  gpu=torch.cuda.get_device_name(), conv_calls=conv)
    print(f"Loaded {name} on {report['gpu']} in {report['load_s']:.2f}s", flush=True)

    if name in ("pilot_reference", "pilot_fast"):
        return pilot_stream(model, prompt, root, pilot, long_row, resources, report, cfg)
    if name == "pipeline":
        return pipeline(model, prompt, root, rows, clip, resources, report, repeat)
    if name in ("gpu_reference", "gpu_fast"):
        return gpu_only(model, prompt, root, rows, clip, resources, report, repeat)

    def batches(items):
        return read_batches(items, root, prompt, resources, cfg.readers)

    report["warmup"] = timed(model, batches([long_row]), resources, False)
    report["warm_generation"] = generate(model, prompt, clip, resources)
    print("Warmup", report["warmup"], report["warm_generation"], flush=True)
    report["outputs"] = timed(model, batches(rows), resources, True)
    report["forward_s"] = []
    report["generation"] = []
    for i in range(repeat):
        result = timed(model, batches(rows), resources, False)
        decoded = generate(model, prompt, clip, resources)
        report["forward_s"].append(result["seconds"])
        report["generation"].append(decoded)
        print(f"Round {i+1} | 32 clips {result['seconds']:.3f}s | generation {decoded['seconds']:.3f}s", flush=True)
    if initial != trainable_hash(model):
        raise ValueError("Model state changed")
    report["clips_s"] = len(rows) / statistics.median(report["forward_s"])
    report["hardware"] = resources.sample()
    folder = RUN / "preflight"
    folder.mkdir(parents=True, exist_ok=True)
    if name != "reference":
        ref = json.loads((folder / "speed_reference.json").read_bytes())
        if any(ref[k] != report[k] for k in ("revision", "seed", "cache", "adapters", "sources", "samples", "torch")):
            raise RuntimeError("Different reference setup")
        changed = sum(a != b for a, b in zip(ref["outputs"]["ids"], report["outputs"]["ids"], strict=True))
        report["comparison"] = dict(speedup=report["clips_s"]/ref["clips_s"], changed_top1=changed,
                                  delta_nll=report["outputs"]["nll"]-ref["outputs"]["nll"],
                                  same_generation=report["generation"][0]["ids"] == ref["generation"][0]["ids"])
    vc.write_json(folder / f"speed_{name}.json", report)
    print(report["clips_s"], report.get("comparison"), report["hardware"], flush=True)


def pilot_stream(model, prompt, root, pilot, long_row, resources, report, cfg):
    """Use the first eight real pilot windows in sampler order, with no optimizer."""
    from pilot_preload import batches
    qwen_runtime.use_gpu_lookup(model, resources)
    fast = report["name"] == "pilot_fast"
    upload = torch.cuda.Stream() if fast else None
    rows = list(pilot)
    random.Random(cfg.seed).shuffle(rows)
    rows = rows[:8 * cfg.effective_batch]
    report.update(samples=len(rows), sources=Counter(r.source for r in rows))
    print(f"Pilot forward pass | {len(rows)} samples | {report['sources']}", flush=True)
    report["warmup"] = timed(model, read_batches([long_row], root, prompt, resources, cfg.readers),
                             resources, False)
    sizes, offsets = [], []

    def stream():
        clips = prefetch(rows, lambda row: read_clip(root, row), cfg.readers, resources.depth)
        for i, window in enumerate(itertools.batched(clips, cfg.effective_batch)):
            def groups():
                for group in microbatches(window, cfg.max_microbatch, resources.free, first=i == 0):
                    sizes.append(len(group))
                    offsets.extend((c.row.task, c.row.index) for c in group)
                    yield group
            for batch, _ in batches(groups(), prompt, resources, upload):
                yield batch
    result = timed(model, stream(), resources, True)
    if trainable_hash(model) != report["adapters"] or sum(sizes) != len(rows):
        raise RuntimeError("Pilot inputs or parameters changed")
    report.update(outputs=result, batch_sizes=Counter(sizes),
                  order=hashlib.sha256(json.dumps(offsets).encode()).hexdigest(),
                  clips_s=len(rows)/result["seconds"], hardware=resources.sample())
    folder = RUN / "preflight"
    if fast:
        ref = json.loads((folder / "speed_pilot_reference.json").read_bytes())
        if any(report[k] != ref[k] for k in ("order", "adapters", "revision", "gpu", "cache", "torch")):
            raise RuntimeError("Incompatible pilot reference")
        changed = sum(a != b for a, b in zip(ref["outputs"]["ids"], result["ids"], strict=True))
        report["comparison"] = dict(speedup=report["clips_s"]/ref["clips_s"], changed_top1=changed,
                                    delta_nll=result["nll"]-ref["outputs"]["nll"])
    vc.write_json(folder / ("speed_" + report["name"] + ".json"), report)
    print(report["sources"], report["batch_sizes"], report["clips_s"], result["targets"],
          report.get("comparison"), report["hardware"], flush=True)


@torch.inference_mode()
def gpu_only(model, prompt, root, rows, clip, resources, report, repeat):
    """Time only CUDA-resident forward passes. Materialize all inputs before timing."""
    qwen_runtime.use_gpu_lookup(model, resources)
    if any(not p.is_cuda for p in model.parameters()):
        raise RuntimeError("A model parameter is not on CUDA")
    batches = list(read_batches(rows, root, prompt, resources, 4))
    from pilot_preload import tensors
    if any(not t.is_cuda for b in batches for t in tensors(b)):
        raise RuntimeError("A batch tensor is not on CUDA")
    report["outputs"] = timed(model, batches, resources, True)
    report["warm_generation"] = generate(model, prompt, clip, resources)
    report["generation"], report["cuda_s"] = [], []
    for _ in range(repeat):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        resources.check()
        begin.record()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for batch in batches:
                model.target_logits(**batch)
        end.record()
        end.synchronize()
        report["cuda_s"].append(begin.elapsed_time(end)/1000)
        report["generation"].append(generate(model, prompt, clip, resources))
        print("GPU seconds", report["cuda_s"][-1], flush=True)
    report["clips_s"] = len(rows)/statistics.median(report["cuda_s"])
    report["hardware"] = resources.sample()
    if trainable_hash(model) != report["adapters"]:
        raise RuntimeError("Unexpected change to model")
    folder = RUN / "preflight"
    folder.mkdir(exist_ok=True, parents=True)
    if report["name"] == "gpu_fast":
        ref = json.loads((folder / "speed_gpu_reference.json").read_bytes())
        if any(ref[k] != report[k] for k in ("revision", "seed", "cache", "adapters", "sources", "samples", "torch", "gpu")):
            raise RuntimeError("Incompatible GPU reference")
        changed = sum(a != b for a, b in zip(ref["outputs"]["ids"], report["outputs"]["ids"], strict=True))
        report["comparison"] = dict(speedup=report["clips_s"]/ref["clips_s"], changed_top1=changed,
                                  delta_nll=report["outputs"]["nll"]-ref["outputs"]["nll"],
                                  same_generation=report["generation"][0]["ids"] == ref["generation"][0]["ids"])
    vc.write_json(folder / ("speed_" + report["name"] + ".json"), report)
    print(report["clips_s"], report.get("comparison"), report["hardware"], flush=True)


def pipeline(model, prompt, root, rows, clip, resources, report, repeat):
    from pilot_preload import batches

    folder = RUN / "preflight"
    ref = json.loads((folder / "speed_fused.json").read_bytes())
    if any(ref[k] != report[k] for k in ("revision", "seed", "cache", "adapters", "sources", "samples", "torch")):
        raise RuntimeError("Incompatible fused reference")
    upload = torch.cuda.Stream()
    report["cases"] = {}

    def inputs(size, readers, overlap):
        stream = prefetch(rows, lambda row: read_clip(root, row), readers, resources.depth)
        groups = itertools.batched(stream, size)
        for batch, _ in batches(groups, prompt, resources, upload if overlap else None):
            yield batch

    for label, size, readers, overlap in [
            ("staged", 1, 4, True), ("gpu_lookup", 1, 4, True), ("gpu_12", 1, 12, True),
            ("gpu_pair", 2, 4, True), ("gpu_four", 4, 4, True)]:
        resources.check()
        if label == "gpu_lookup":
            qwen_runtime.use_gpu_lookup(model, resources)
        torch.cuda.reset_peak_memory_stats()
        results = timed(model, inputs(size, readers, overlap), resources, True)
        changed = sum(a != b for a, b in zip(ref["outputs"]["ids"], results["ids"], strict=True))
        times = [timed(model, inputs(size, readers, overlap), resources, False)["seconds"]
                 for _ in range(repeat)]
        decoded = [generate(model, prompt, clip, resources) for _ in range(repeat)]
        case = dict(batch=size, readers=readers, forward_s=times, clips_s=len(rows)/statistics.median(times),
                    changed_vs_fused=changed, nll=results["nll"], generation=decoded, hardware=resources.sample())
        report["cases"][label] = case
        print(label, case, flush=True)
        vc.write_json(folder / "speed_pipeline.json", report)
    if trainable_hash(model) != report["adapters"]:
        raise ValueError("Model state changed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("reference", "fla", "fused", "pipeline", "gpu_reference", "gpu_fast",
                                            "pilot_reference", "pilot_fast"))
    args = parser.parse_args()
    with FileLock(RUN / "cache.lock", timeout=0), FileLock(RUN / "train.lock", timeout=0):
        torch.set_grad_enabled(False)
        run(args.profile)
