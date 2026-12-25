"""Replay real epoch-4 optimizer windows on CUDA. Never publish benchmark weights."""
import argparse
import gc
import json
import random
import time
from pathlib import Path

from filelock import FileLock
import torch

import qwen_runtime
from benchmark_qwen import trainable_hash
from control import RUN, ROOT
from epoch_bleurt import commits
from epochs import digest
from full_data import Plan, population, sample, SCHEDULE
from grounding import GroundedAlignment
from pilot_step import keep_activations, update
from storage_paths import FEATURES
from train_data import read_clip, prefetch
from train_full import settings, verify_rate
from train_pilot import Pilot, Resources, microbatches
from train_vocab import VOCAB_DIR
from video_alignment import Partners, POLICY


def replay(blocks):
    folder = ROOT / "preserved_weight/before_epoch3_restart/original"
    row = next(r for r in commits(folder) if r[0] == 3)
    path = folder / row[2]
    assert digest(path) == row[3]
    spec = json.loads((folder / "foundation/settings.json").read_bytes())["spec"]
    assert json.loads(json.dumps(SCHEDULE)) == spec["schedule"]
    spec["schedule"] = SCHEDULE
    out = RUN / "preflight" / time.strftime("grounding-%Y%m%d-%H%M%S")
    out.mkdir()
    cfg = settings(Plan())
    qwen_runtime.activate(cfg.kernel_profile)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(VOCAB_DIR, local_files_only=True)
    cache = FEATURES / spec["features"]
    res = Resources()
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    pools, _ = population()
    partners = Partners(pools, POLICY)
    _, rows, _ = sample(pools, Plan(), 4)
    run = Pilot(cfg, res, cache, spec, tokenizer, rows, [], 1, folder=out, total_steps=18000)
    if trainable_hash(run.model) != spec["initial"]:
        raise ValueError("Unexpected initialization")
    run.prompt.sentence_history_dropout = .10
    stream = torch.cuda.Stream()
    reference = {}
    print("Grounding replay", out, torch.cuda.get_device_name(), flush=True)
    for trial, keep in enumerate([8, *blocks]):
        run.optim.zero_grad(set_to_none=True)
        gc.collect()
        torch.cuda.empty_cache()
        run.restore(path)
        verify_rate(run, cfg, 18000)
        run.model.train()
        keep_activations(run.model, keep)
        queue = list(rows)
        run.sampler.shuffle(queue)
        job = GroundedAlignment(partners, cache, out, 4, trial+1)
        # Only the warmup executes the sparse rollout. Compare ordinary windows
        # with identical alignment choices and dropout random streams.
        job.windows = 0 if trial == 0 else 2
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for j in range(2):
            start = time.perf_counter()
            window = tuple(prefetch(queue[j*16:j*16+16], lambda r: read_clip(cache,r),
                                    cfg.readers, res.depth))
            job.prepare(window)
            groups = microbatches(window, cfg.max_microbatch, res.batch_free)
            loss, count, norm = update(run.model, run.optim, run.scheduler, groups, run.prompt,
                                       res, stream, cfg.grad_clip, alignment=job)
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-start
            times.append(elapsed)
            state = trainable_hash(run.model)
            if not trial:
                continue
            key = (count, loss, state)
            ref = reference.setdefault(j, key)
            result = dict(trial=trial, keep=keep, window=j, seconds=elapsed,
                          clips_s=16/elapsed, tokens=count, loss=loss, norm=float(norm),
                          identical_update=key == ref, parameters=state,
                          allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                          free_gib=res.free(), replay_error=job.worst_replay)
            print(json.dumps(result), flush=True)
            with (out / "comparison.jsonl").open("a") as f:
                f.write(json.dumps(result)+"\n")
        print("trial",trial,"blocks",keep,"seconds",sum(times),"rollouts",job.rollouts,
              "penalties",job.penalties,flush=True)
    print("Complete. No optimizer updates saved.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("blocks", nargs="*", type=int, default=[8, 12, 16, 8])
    with FileLock(RUN/"train.lock", timeout=0), FileLock(RUN/"cache.lock", timeout=0):
        replay(parser.parse_args().blocks)
