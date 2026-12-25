"""Explicit, inference-only GPU check of cached versus directly encoded training clips."""
import gc
import json

from filelock import FileLock, Timeout
import torch

from control import RUN
from download_qwen import DEST, REV
from train_data import Prompt, read_clip, select
from train_model import load_model
from train_pilot import Resources, Settings, transfer
from train_vocab import VOCAB_DIR, load_map
import validation_cache as vc
from verify_pilot_parity import compare, fixtures


def differences(actual, reference, *, top1=False):
    if actual.shape != reference.shape or actual.dtype != reference.dtype or actual.numel() == 0:
        raise ValueError("Incompatible tensors")
    delta = actual.float() - reference.float()
    if not torch.isfinite(delta).all():
        raise FloatingPointError("Non-finite GPU parity result")
    result = dict(exact=torch.equal(actual, reference), max_abs=delta.abs().max().item(),
                  rms=delta.square().mean().sqrt().item())
    if top1:
        result["changed_top1"] = int((actual.argmax(-1) != reference.argmax(-1)).sum())
    return result


@torch.inference_mode()
def direct_features(rows, root, processor, prompt, mapping, resources):
    import vision_features as vf

    visual = vf.load_vision()
    direct = []
    for row in rows:
        resources.check()
        cached, grid, pixels = compare(row, root, processor, prompt, mapping)
        # Use the native tower without the cache's batched attention replacement.
        features = visual(pixels.to(device="cuda", dtype=torch.bfloat16),
                          grid_thw=grid.cuda()).pooler_output.cpu()
        if features.shape != cached.features.shape or not torch.isfinite(features).all():
            raise ValueError("Invalid direct vision output")
        direct.append(features)
    return direct


@torch.inference_mode()
def project(model, prompt, clip):
    batch = transfer(prompt.batch([clip]))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        scores, targets = model.target_logits(**batch, bypass=True)
    return scores[:, :model.text_rows].cpu(), targets.cpu()


def compare_logits(rows, root, prompt, mapping, direct, resources):
    from dataclasses import replace

    model = load_model(mapping, guard=resources.check).eval()
    results = []
    for row, features in zip(rows, direct, strict=True):
        resources.check()
        cached = read_clip(root, row)
        actual, targets = project(model, prompt, cached)
        resources.check()
        reference, expected = project(model, prompt, replace(cached, features=features))
        if not torch.equal(targets, expected):
            raise ValueError("Supervision positions changed")
        results.append(dict(source=row.source, offset=row.index, targets=targets.numel(),
                            vision=differences(cached.features, features),
                            logits=differences(actual, reference, top1=True)))
        print(f"{len(results)}/{len(rows)} | {row.source} | {results[-1]['logits']}", flush=True)
    return results


def run():
    import vision_features as vf
    from transformers import AutoProcessor, AutoTokenizer

    root = vf.OUT / vf.signature()
    vc.verify_training(vc.train_snapshot(), {"training": str(root)})
    for test in (False, True):
        plan = vc.read_plan(test=test)
        if plan:
            marker = vc.log_folder(plan["spec"]) / "complete.json"
            if not marker.exists() or json.loads(marker.read_bytes()) != plan["spec"]:
                raise RuntimeError("Wait for the queued feature caches to finish")
    resources = Resources()
    seed = Settings().seed
    torch.manual_seed(seed)
    rows = fixtures(select("train", seed))
    mapping = load_map()
    processor = AutoProcessor.from_pretrained(DEST, local_files_only=True)
    prompt = Prompt(AutoTokenizer.from_pretrained(VOCAB_DIR, local_files_only=True))
    direct = direct_features(rows, root, processor, prompt, mapping, resources)
    del processor
    gc.collect()
    torch.cuda.empty_cache()
    resources.check()
    results = compare_logits(rows, root, prompt, mapping, direct, resources)
    exact = all(r["vision"]["exact"] and r["logits"]["exact"] for r in results)
    report = dict(cache=root.name, revision=REV, seed=seed, exact=exact, fixtures=results,
                  hardware=resources.sample())
    folder = RUN / "preflight"
    folder.mkdir(exist_ok=True, parents=True)
    vc.write_json(folder / "gpu_parity.json", report)
    if not exact:
        raise SystemExit("Differences detected. Review runs/preflight/gpu_parity.json before the pilot.")


def main():
    # Take the same exclusive locks as the training launcher before touching CUDA.
    try:
        with FileLock(RUN / "cache.lock", timeout=0), FileLock(RUN / "train.lock", timeout=0):
            run()
    except Timeout as error:
        raise SystemExit("Cache or trainer active. GPU preflight did not start.") from error


if __name__ == "__main__":
    main()
