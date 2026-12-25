"""Post-LoRA disposable load test. Never publishes training weights or scores."""
import argparse
from collections import Counter
import csv
from dataclasses import asdict
import hashlib
import io
import json
import math
import os
from pathlib import Path
import random
import shutil
from statistics import mean, median
from tempfile import TemporaryDirectory
import time
import uuid

from filelock import FileLock
from safetensors.torch import save_file
import torch

from control import RUN
from download_qwen import REV
from epoch_bleurt import publish
from full_data import VAL, Validation
from qlora_pipeline import Alignment, VisualPrefixes
from qlora_recovery import check_optimizer
from qlora_stage import QLoRA, Recipe, specification, verified_parent
import qwen_runtime
from storage_paths import FEATURES
from train_data import BLOCK, Prompt, Row, training_io
from train_full import config_hash, verify_rate
from train_launch import completed_cache
from train_pilot import Resources, Settings
from train_vocab import prepare_vocab
from video_alignment import Partners


OUTPUT = RUN/"qlora96"/"load"
CAPTIONS = (
    "First open the wooden cabinet near the kitchen sink and then remove the large yellow bowl.",
    "Close the upper cabinet and push the small blue pitcher back into the kitchen drawer.",
    "Several children walked along a forest trail yesterday to explore the old bridge above the river.",
    "The woman will lift the heavy red box onto the table before the visitors arrive tomorrow.",
    "Please lower that box beneath the table and leave more space for the other students.",
    "A team of local researchers discussed recent changes in ocean temperature during their monthly meeting.",
    "First add the chopped onions to the pan and then stir the vegetables carefully with a spoon.",
    "Please remove the vegetables from the hot pan and place them on a plate next to the stove.",
)
OPTIONS = {
    "default": {},
    "raw": dict(cpu_preload=False),
    "eight": dict(resident=8,adaptive=False),
    "twelve": dict(resident=12,adaptive=False),
    "full-table": dict(cache_rows=0),
    "full-raw": dict(cache_rows=0,cpu_preload=False),
    "original": dict(optimized=False,fused_optimizer=False,resident=8,adaptive=False,
                     cache_rows=0,cpu_preload=False,overlap=False),
    "control": dict(targeted=False),
}


def make_recipe(variant, *, pilot=True, lr=2.e-5, epochs=None, patience=None):
    # Preserve the validated 200-step pilot identity independently of the full schedule.
    if epochs is None:
        epochs = 3 if pilot else 8
    if patience is None:
        patience = 2 if pilot else 3
    return Recipe(lr=lr,epochs=epochs,patience=patience,pilot=pilot,**OPTIONS[variant])


def synthetic_rows(n, split):
    # Preserve the refinement mix to within one draw per domain.
    if split == "train":
        ratios = [("alphabet","asl-alphabet",1),("words","asl-citizen",5),("words","wlasl",3),
                  ("words","ms-asl",1),("sentences","how2sign",35),("sentences","openasl",55)]
    elif split == "val":
        ratios = [("sentences","how2sign",50),("sentences","openasl",50)]
    else:
        raise ValueError("Synthetic train or validation only")
    rows, counts = [], Counter()
    for task,domain,percent in ratios:
        count = n-len(rows) if domain=="openasl" else round(n*percent/100)
        for j in range(count):
            index = counts[task]
            counts[task] += 1
            tag = f"synthetic-{split}-{domain}-{j}"
            if task=="sentences":
                frames = (216,96,160)[(j//8)%3] if j%19!=18 else 24
                text = CAPTIONS[j%len(CAPTIONS)]
            elif task=="words":
                frames, text = 16, ("tree","garden","quiet")[j%3]
            else:
                frames, text = 1, "D"
            meta = dict(dataset=domain,frames=frames,id=tag,sha256=hashlib.sha256(tag.encode()).hexdigest(),
                        source=f"simulation-{domain}-{split}")
            rows.append(Row(task,split,index,meta,text))
    return rows


def shards(rows, folder, seed):
    """Write temporary correctly indexed BF16 grids, without opening the real caches."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for task in sorted({r.task for r in rows}):
        subset = [r for r in rows if r.task==task]
        for begin in range(0,len(subset),BLOCK):
            chunk = subset[begin:begin+BLOCK]
            values, metadata = {}, []
            for slot,row in enumerate(chunk):
                info = row.record
                frames = info["frames"]
                t = min(16,max(1,frames//2))
                n = 1 if task=="alphabet" else t*2
                indices = [round(i*(frames-1)/max(1,n-1)) for i in range(n)]
                times = [i/25 for i in indices]
                metadata.append([task,row.source,info["id"],info["sha256"],[t,14,14],indices,times])
                x = torch.randn((49*t,4096),generator=generator)
                x[:,row.index%3::6] += .1
                values[str(slot)] = x.bfloat16()
            path = folder/task if chunk[0].split=="val" else folder
            path.mkdir(exist_ok=True)
            save_file(values,path/chunk[0].shard,metadata={"rows":json.dumps(metadata),"revision":REV})


def exercise(folder,validation,run,output):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    run.train(1)
    torch.cuda.synchronize()
    train_seconds = time.perf_counter()-start
    peak = torch.cuda.max_memory_allocated()/2**30
    with (folder/"loader.csv").open(encoding="utf8") as f:
        stats = list(csv.DictReader(f))
    with (folder/"hardware.csv").open(encoding="utf8") as f:
        hardware = list(csv.DictReader(f))
    with (folder/"throughput.csv").open(encoding="utf8") as f:
        timing = [r for r in csv.DictReader(f) if r["phase"]=="training" and int(r["done"])]
    wall = [float(s["update_ms"])/1000 for s in stats]
    if len(timing)!=len(wall) or len(wall)<10:
        raise ValueError("Missing training timings")
    # Use phase time, including input stalls and telemetry, for the decision.
    elapsed = [int(r["done"])/float(r["clips_s"]) for r in timing]
    steady = [b-a for a,b in zip(elapsed[1:-1],elapsed[2:],strict=True)]
    verify_rate(run,run.cfg,run.recipe.steps)
    if (len(wall)!=len(run.train_rows)//16 or run.step!=len(wall)
            or run.scheduler.last_epoch!=run.step or len(run.params)!=192
            or run.train_stats["train_clips"]!=len(run.train_rows)
            or not math.isfinite(run.train_stats["train_loss"])):
        raise RuntimeError("Synthetic optimizer coverage failed")
    trainable = run.model.model.trainable_state()
    if (len(trainable)!=192 or any(not torch.isfinite(t).all() or not t.count_nonzero()
                                    for t in trainable.values())):
        raise ValueError("Disconnected or non-finite QLoRA weights")
    print(f"Synthetic training | {len(wall)} updates | {mean(steady):.3f} s per warm update "
          f"| peak allocated {peak:.3f} GiB",flush=True)
    # Exercise generation, reference loss and control panel on disposable inputs.
    scores = run.validate(1)
    if len(run.predictions)!=len(validation) or not math.isfinite(scores["val_loss"]):
        raise RuntimeError("Invalid synthetic validation coverage")
    # Verify the native checkpoint round trip before discarding all synthetic state.
    with io.BytesIO() as buf:
        run.save(buf)
        buf.seek(0)
        state = torch.load(buf,map_location="cpu",weights_only=True)
    check_optimizer(run,state)
    with torch.no_grad():
        run.params[-1].zero_()
    run._restore_state(state)
    if any(not torch.equal(trainable[k],v) for k,v in run.model.model.trainable_state().items()):
        raise RuntimeError("QLoRA save/reload mismatch")
    verify_rate(run,run.cfg,run.recipe.steps)
    return dict(output, complete=True, step=run.step, count=len(validation), input_tokens=run.train_stats["train_tokens"],
                train_seconds=train_seconds, synthetic_val_seconds=scores["val_seconds"],
                synthetic_generated_tokens=sum(r["tokens"] for r in run.predictions),
                seconds_per_update=wall, steady_seconds=steady,warm_mean=mean(steady),warm_median=median(steady),
                peak_allocated_gib=peak, peak_device_gib=max(float(r["vram_gib"]) for r in hardware),
                peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                replay_error=run.train_stats["alignment"]["max_replay_error"],
                pairs=run.train_stats["alignment"]["pairs"],targeted=run.train_stats["alignment"]["targeted"],
                rollouts=run.train_stats["alignment"]["rollouts"],io=run.io_stats,
                blocks=run.train_stats["resident_updates"],restore_verified=True)


def test_load(variant,windows,lr):
    ref, parent, interface, modules, lengths = verified_parent()
    recipe = make_recipe(variant, lr=lr)
    if not 10 <= windows <= 64 or os.environ.get("S2S_TRAIN_MAILBOX"):
        raise ValueError("Use an isolated 10–64 update load test")
    os.environ["HF_HUB_OFFLINE"] = "1"
    qwen_runtime.activate("fused")
    from transformers import AutoTokenizer
    import vision_features as vf

    cfg = Settings(lr=recipe.lr,kernel_profile="fused",preload=True,gpu_lookup=not recipe.cache_rows,
                   resident_blocks=recipe.resident,mtp_mode="off")
    vocab = prepare_vocab()
    spec = specification(recipe,cfg,vf.signature(),vocab,ref,parent,interface)
    output = dict(synthetic=True,variant=variant,recipe=asdict(recipe),parent_sha256=ref["sha256"],
                  signature=config_hash(spec),windows=windows,seed=cfg.seed)
    if shutil.disk_usage(FEATURES).free < (windows*16*7+500)*2**20:
        raise OSError("Insufficient temporary feature space")
    OUTPUT.mkdir(parents=True,exist_ok=True)
    dest = OUTPUT/f"{variant}-{uuid.uuid4().hex}.json"
    print("Isolated synthetic QLoRA96 stress report",dest,flush=True)
    with TemporaryDirectory(prefix="qlora-load-",dir=FEATURES) as g, \
            TemporaryDirectory(prefix="work-",dir=OUTPUT) as e, training_io():
        cache, folder = Path(g), Path(e)
        rows, val_rows = synthetic_rows(16*windows,"train"), synthetic_rows(8,"val")
        shards(rows,cache,31)
        shards(val_rows,folder,32)
        resources = Resources()
        resources.cpu_prompt = None
        if recipe.cpu_preload and recipe.overlap:
            host = Prompt(AutoTokenizer.from_pretrained(vocab,local_files_only=True))
            host.tok = VisualPrefixes(host.tok)
            host.sentence_history_dropout = spec["history_dropout"]
            resources.cpu_prompt = host
        random.seed(cfg.seed)
        torch.manual_seed(cfg.seed)
        tokenizer = AutoTokenizer.from_pretrained(vocab,local_files_only=True)
        val = Validation(folder,val_rows,cfg.readers,resources)
        pools = {domain:[r for r in rows if r.source==domain] for domain in VAL}
        partners = Partners(pools,spec["alignment"])
        run = QLoRA(cfg,resources,cache,spec,tokenizer,rows,val,1,folder=folder,recipe=recipe,
                    modules=modules,lengths=lengths,verify_initial=False,low_memory=False)
        run.alignment = Alignment(partners,cache,folder,1,1,word_loops=True,targeted=recipe.targeted)
        try:
            report = exercise(folder,val,run,output)
        finally:
            # Release any memory-mapped feature views before Windows removes the shards.
            del run
            import gc
            gc.collect()
    publish(dest,report)
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant",choices=OPTIONS,default="default")
    parser.add_argument("--windows",type=int,default=12)
    parser.add_argument("--lr",type=float,default=2e-5)
    args = parser.parse_args()
    # completed_cache probes cache.lock itself. Acquire exclusive ownership
    # immediately afterwards, like the supervised production launcher.
    completed_cache()
    with FileLock(RUN/"train.lock",timeout=0), FileLock(RUN/"cache.lock",timeout=0):
        test_load(args.variant,args.windows,args.lr)
