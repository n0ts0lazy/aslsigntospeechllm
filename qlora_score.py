"""Asynchronous CPU-only diagnostics for verified, committed QLoRA epochs."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys

from control import ROOT, RUN
from epoch_bleurt import commits, publish, validate_predictions
from filelock import FileLock


def queue(folder):
    # No telemetry failure should invalidate an already committed checkpoint.
    try:
        with (folder/"cpu_scores.log").open("ab") as log:
            subprocess.Popen([sys.executable,"-B","-u","-X","utf8","qlora_score.py",str(folder)],
                             cwd=ROOT,env=dict(os.environ,CUDA_VISIBLE_DEVICES="-1",HF_HUB_OFFLINE="1",
                                               TOKENIZERS_PARALLELISM="false",OMP_NUM_THREADS="5"),
                             stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                             creationflags=subprocess.CREATE_NO_WINDOW|subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    except OSError as exc:
        print("CPU metric launch failed. Retry qlora_score.py for this run.",exc,flush=True)


def score(folder):
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",HF_HUB_OFFLINE="1",TOKENIZERS_PARALLELISM="false")
    from eval_metrics import bleurt_scores
    from full_data import VAL
    from storage_paths import SELECTION
    from train_data import select
    from translation_checks import summarize
    import torch

    folder = folder.resolve()
    if folder.parent != (RUN/"qlora96").resolve():
        raise ValueError("Expected an existing QLoRA run")
    settings = json.loads((folder/"settings.json").read_bytes())
    spec = settings["spec"]
    raw = (SELECTION/"sentences_val.jsonl").read_bytes()
    if (spec["stage"]!="QLoRA96" or spec["validation"]!=VAL
            or hashlib.sha256(raw).hexdigest()!=spec["files"]["sentences_val.jsonl"]
            or hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()!=settings["signature"]):
        raise ValueError("Unexpected settings or validation file")
    manifest = [json.loads(line) for line in raw.splitlines()]
    if any(r.get("split","val")!="val" for r in manifest):
        raise ValueError("Non-validation data")
    refs = {i:r["text"].strip() for i,r in enumerate(manifest)}
    panel = [r.index for r in select("val",42)]
    output = folder/"scores"
    output.mkdir(exist_ok=True)
    with FileLock(output/"cpu.lock",timeout=0):
        for epoch,sig,name,sha,metrics in commits(folder):
            if Path(name).name!=name or sig!=settings["signature"]:
                raise ValueError("Wrong checkpoint or signature")
            path = output/Path(name).with_suffix(".json").name
            if path.exists() or not (folder/name).is_file():
                continue
            data = (folder/name).read_bytes()
            if hashlib.sha256(data).hexdigest()!=sha:
                raise ValueError("Checkpoint digest mismatch")
            state = torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
            if state["step"]!=json.loads(metrics)["step"] or json.loads(json.dumps(state["spec"]))!=spec:
                raise ValueError("Changed checkpoint contents")
            docs = validate_predictions(state["predictions"],manifest,VAL)
            del data,state
            checks = summarize(manifest,docs,spec["settings"]["max_new_tokens"],panel)
            def progress(n,total):
                publish(output/"activity.json",dict(checkpoint=name,state="scoring",done=n,total=total))
            scores = bleurt_scores(refs,{epoch:docs},controls=set(panel),progress=progress)[epoch]
            if torch.cuda.is_initialized():
                raise RuntimeError("Expected CPU evaluation")
            publish(path,dict(epoch=epoch,signature=sig,checkpoint=name,sha256=sha,count=len(refs),
                              metric="BLEURT-20",scores=scores,diagnostics=checks))
            print(f"Validated QLoRA epoch {epoch} | BLEURT {scores['mean']:.6f}",flush=True)


if __name__ == "__main__":
    score(Path(sys.argv[1]))
