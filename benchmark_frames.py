"""Paired 32 vs 64 frames. The only eligible model is the committed epoch 8 retry."""
import argparse
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
from contextlib import closing
from time import perf_counter

import numpy as np
from filelock import FileLock

from control import ROOT, RUN
from epochs import digest
from frame_checkpoint import OUT, FULL, connect, committed_epoch, settings
from frame_panel import ARMS, GIB, decode_pair, frame_hashes, manifest, memory_check, selection
from validation_cache import write_json


def check_checkpoint(signature, sha):
    with closing(connect()) as db:
        verified = committed_epoch(db, signature)
    if not verified or verified[1] != sha:
        raise RuntimeError("Expected a validated epoch 8 checkpoint")
    return FULL / verified[0]


def verify_panel(config):
    path = OUT / "panel.json"
    if digest(path) != (OUT / "panel.sha256").read_text().strip():
        raise ValueError("Panel digest mismatch")
    panel = json.loads(path.read_bytes())
    spec = config["spec"]
    records = manifest(spec)
    chosen = selection(records)
    if (panel["signature"] != config["signature"] or panel["epoch"] != 8 or panel["split"] != "val"
            or panel["size"] != 224 or panel["max_new_tokens"] != spec["settings"]["max_new_tokens"]
            or len(chosen) != len(panel["items"])
            or any(any(row[k] != v for k, v in wanted.items())
                   for wanted, row in zip(chosen, panel["items"], strict=True))):
        raise ValueError("Wrong benchmark plan")
    return panel, records


def guard():
    import torch
    memory_check()
    if torch.cuda.mem_get_info()[0] < 2.2 * GIB:
        raise MemoryError("Desktop VRAM reserve reached during benchmark")


def progress(stage, done, total):
    print(f"{stage} | {done}/{total}", flush=True)
    write_json(OUT / "progress.json", dict(stage=stage, done=done, total=total))


def order(item):
    return (32, 64) if item["first"] == 32 else (64, 32)


def encode(items, records):
    import torch
    import vision_features as vf
    from train_data import Row, Clip
    from download_qwen import DEST
    processor = vf.Qwen3VLVideoProcessor.from_pretrained(DEST, local_files_only=True)
    model = vf.load_vision()
    guard()
    features = {}
    for j, item in enumerate(items, 1):
        memory_check(4)
        index = item["index"]
        record = records[index]
        row = Row("sentences", "val", index, record, record["text"].strip())
        start = perf_counter()
        pair = decode_pair(record)
        if frame_hashes(pair) != item["sample_digests"]:
            raise ValueError(f"Pixel or timestamp mismatch for row {index}")
        shared = perf_counter() - start
        for n in order(item):
            torch.cuda.synchronize()
            start = perf_counter()
            x, grids = vf.encode(model, processor, [pair[n]], gpu_processor=True)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            if grids != [[n // 2, 14, 14]] or tuple(x.shape) != (49 * n // 2, 4096):
                raise ValueError("Incorrect visual grid")
            clip = Clip(row, x, tuple(grids[0]), tuple(pair[n][2]))
            features[index, n] = (clip, elapsed, shared)
            guard()
        progress("encoding", j, len(items))
    return features


def load_saved(path, sha, config, records):
    import torch
    from epoch_bleurt import validate_predictions
    from train_vocab import VOCAB_DIR
    from download_qwen import REV
    if digest(path) != sha:
        raise ValueError("Checkpoint checksum mismatch")
    spec = config["spec"]
    if (REV != spec["revision"] or digest(VOCAB_DIR / "manifest.json") != spec["files"]["manifest.json"]
            or spec["settings"]["mtp_mode"] != "off" or spec["settings"]["max_new_tokens"] != 128):
        raise ValueError("Incompatible decoder or tokenizer")
    for name, expected in spec["files"].items():
        if name.endswith(".py") and digest(ROOT / name) != expected:
            raise ValueError("Trainer code changed since commit: " + name)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state["step"] != 8000 or state["scheduler"]["last_epoch"] != 8000
            or json.loads(json.dumps(state["spec"])) != spec):
        raise ValueError("Mismatched validation checkpoint")
    saved = validate_predictions(state["predictions"], records, spec["validation"])
    return state["modules"], saved


def generate(model, prompt, clip, limit):
    import torch
    from train_pilot import transfer
    batch = prompt.batch([clip], with_target=False)
    if "labels" in batch or "history_dropout" in batch:
        raise ValueError("Supervised generation input")
    torch.cuda.synchronize()
    start = perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model.generate(**transfer(batch), eos_token_id=prompt.stops,
                                    max_new_tokens=limit, guard=guard)
    torch.cuda.synchronize()
    return prediction, perf_counter() - start


def decode(items, features, modules, saved, panel_hash, sha, config):
    import torch
    from transformers import AutoTokenizer
    from train_pilot import Resources, transfer
    from train_data import Prompt
    from train_model import load_model
    from train_vocab import load_map, VOCAB_DIR
    import qwen_runtime
    prompt = Prompt(AutoTokenizer.from_pretrained(VOCAB_DIR, local_files_only=True))
    model = load_model(load_map(), guard=guard, evaluation=True)
    qwen_runtime.configure_decoder(config["spec"]["settings"]["kernel_profile"])
    qwen_runtime.use_gpu_lookup(model, Resources())
    model.restore_trainable(modules)
    model.eval().requires_grad_(False)
    for n in ARMS:
        generate(model, prompt, features[items[0]["index"], n][0], 3)
    for j, item in enumerate(items, 1):
        i = item["index"]
        check_checkpoint(config["signature"], sha)
        results = {}
        for n in order(item):
            clip, encode_seconds, shared = features[i, n]
            guard()
            torch.cuda.reset_peak_memory_stats()
            tokens, seconds = generate(model, prompt, clip, 128)
            peak = torch.cuda.max_memory_allocated() / GIB
            text = prompt.tok.decode(tokens, skip_special_tokens=True)
            # Reference tokens enter only the separate loss pass.
            batch = prompt.batch([clip])
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = float(model(**transfer(batch)))
            if not math.isfinite(loss):
                raise ValueError("Nonfinite reference loss")
            results[str(n)] = dict(text=text, tokens=len(tokens), loss=loss,
                                   targets=int((batch["labels"] != -100).sum()),
                                   encode_s=encode_seconds, generate_s=seconds, shared_decode_s=shared,
                                   generation_peak_gib=peak)
        write_json(OUT / "pairs" / f"{i}.json", dict(index=i, domain=item["domain"], sha256=sha,
                   panel=panel_hash, cached32_agrees=results["32"]["text"] == saved[i]["text"],
                   results=results))
        progress("paired translations", j, len(items))


def evaluate(sha):
    import qwen_runtime
    config = settings()
    path = check_checkpoint(config["signature"], sha)
    panel, records = verify_panel(config)
    panel_hash = digest(OUT / "panel.json")
    memory_check(9)
    qwen_runtime.activate(config["spec"]["settings"]["kernel_profile"])
    import torch
    torch.set_num_threads(3)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires BF16 CUDA")
    free, total = torch.cuda.mem_get_info()
    if free < 12 * GIB:
        raise MemoryError("Trainer GPU allocations have not cleared or another workload is active")
    # Only the auxiliary benchmark has a reserve. The training process is separate.
    torch.cuda.set_per_process_memory_fraction((free - 2.6 * GIB) / total)
    torch.manual_seed(42)
    items = panel["items"]
    pairs = OUT / "pairs"
    pairs.mkdir(exist_ok=True)
    remaining = []
    for item in items:
        output = pairs / f"{item['index']}.json"
        if output.exists():
            prior = json.loads(output.read_bytes())
            if (prior["sha256"] != sha or prior["panel"] != panel_hash or prior["index"] != item["index"]
                    or set(prior["results"]) != {"32", "64"}):
                raise ValueError("Stale benchmark output")
        else:
            remaining.append(item)
    with torch.inference_mode():
        modules, saved = load_saved(path, sha, config, records)
        if remaining:
            features = encode(remaining, records)
            gc.collect()
            torch.cuda.empty_cache()
            guard()
            decode(remaining, features, modules, saved, panel_hash, sha, config)
            del features
    gc.collect()
    torch.cuda.empty_cache()
    check_checkpoint(config["signature"], sha)
    progress("BLEURT and paired metrics", 0, len(items))
    # BLEURT uses its own Transformers build. Load it before importing Qwen in
    # a fresh CPU interpreter so no decoder implementation leaks into scoring.
    subprocess.run([sys.executable, "-B", "-u", "-X", "utf8", __file__, "score", "--sha", sha],
                   cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"}, check=True)
    check_checkpoint(config["signature"], sha)
    progress("complete", len(items), len(items))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["run", "score"])
    parser.add_argument("--sha", required=True)
    args = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    if args.action == "score":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        from frame_report import report
        config = settings()
        checkpoint = check_checkpoint(config["signature"], args.sha)
        if digest(checkpoint) != args.sha:
            raise ValueError("Unexpected checkpoint")
        panel, records = verify_panel(config)
        report(args.sha, panel, records, digest(OUT / "panel.json"))
    else:
        with FileLock(RUN / "train.lock", timeout=0), FileLock(RUN / "cache.lock", timeout=0), FileLock(FULL / "epoch.lock", timeout=0):
            evaluate(args.sha)
