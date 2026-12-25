"""Replay the frozen benchmark panels with a verified, unmerged ASL adapter."""
import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
ROOT = Path(__file__).resolve().parent
BASE = ROOT / "runs/evaluation"
OUT = BASE / "adapted"
TASKS = ("asl", "arc", "hellaswag", "wikitext", "words", "tempcompass", "videohallucer", "vatex")
LABELS = ("L15", "Q7")


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(ok, message):
    if not ok:
        raise ValueError(message)


def baseline():
    doc = read(BASE / "baseline_manifest.json")
    for name, digest in doc["sha256"].items():
        check(sha(BASE / name) == digest, name)
    return doc


def sources(folder):
    from epoch_bleurt import commits
    b = ROOT / "preserved_weight/v2_base"
    l = read(b / "manifest.json")
    settings = read(folder / "settings.json")
    spec = settings["spec"]
    check(l["finalized"] and l["epoch"] == 15 and l["step"] == 15000, "LoRA selection")
    check(all(l[k] == spec["base"][k] for k in ("epoch", "step", "signature", "sha256", "chrf")), "Parent")
    check(hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest() == settings["signature"], "Settings")
    [(epoch, sig, name, digest, _)] = [row for row in commits(folder) if row[0] == 7]
    check(sig == settings["signature"] and name.startswith("epoch-7-"), "QLoRA selection")
    return {"L15": (b / l["checkpoint"], l["sha256"], l["signature"], 15000),
            "Q7": (folder / name, digest, sig, 7000)}


def load_state(source):
    import torch
    path, digest, signature, step = source
    check(sha(path) == digest, path.name)
    state = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    check(state["step"] == step and
          hashlib.sha256(json.dumps(state["spec"], sort_keys=True).encode()).hexdigest() == signature,
          "Wrong checkpoint metadata")
    return state


def run(label, folder):
    import torch
    import eval_baseline as eb
    import eval_tasks
    import eval_video
    from filelock import FileLock
    from transformers import AutoTokenizer
    from train_vocab import VOCAB_DIR, load_map
    from train_model import load_model
    from control import RUN
    import qwen_runtime

    frozen = baseline()
    check(frozen["revision"] == eb.REV and frozen["seed"] == eb.SEED == 42, "Revision")
    src = sources(folder)
    OUT.mkdir(parents=True, exist_ok=True)
    eb.OUT = OUT
    with FileLock(RUN / "cache.lock", timeout=0), FileLock(RUN / "train.lock", timeout=0), torch.no_grad():
        parent = load_state(src["L15"])
        state = parent if label == "L15" else load_state(src["Q7"])
        check(state["spec"]["revision"] == eb.REV, "Qwen")
        provenance = dict(checkpoint=src[label][0].name, sha256=src[label][1],
                          signature=src[label][2], step=state["step"], parent=src["L15"][1],
                          tensors=len(state["modules"]))
        print(label, provenance, flush=True)

        class AdaptedReport(eb.Report):
            def __init__(self, stage, task, spec, resources):
                # D is the suite's switch for using the spatial and temporal modules.
                check(stage == "D", "Unexpected visual bypass")
                check(spec == read(BASE / f"D_{task}.json")["spec"], f"Panel changed: {task}")
                super().__init__(label, task, spec, resources)
                check(not self.path.exists() or self.data.get("weights") == provenance, "Mixed checkpoints")
                self.data["weights"] = provenance

        eb.Report = eval_tasks.Report = eval_video.Report = AdaptedReport
        qwen_runtime.activate("fused")
        import vision_features  # initializes the project's CPU and visual threading
        resources = eb.EvaluationDevice()
        eval_video.prepare(TASKS, resources)
        tok = AutoTokenizer.from_pretrained(VOCAB_DIR, local_files_only=True)
        vocab = load_map()
        torch.manual_seed(42)
        model = load_model(vocab, guard=resources.check, evaluation=True)
        check(model.text_rows == len(tok) and model.decoder.embed_tokens.weight.size(0) ==
              len(vocab.new_to_old), "Vocabulary")
        qwen_runtime.configure_decoder("fused")
        model.decoder.embed_tokens.cuda()
        if label == "Q7":
            from qlora_layers import StageModel
            wrapped = StageModel(model, parent["modules"], optimized=True, cache_rows=0)
            wrapped.restore_trainable(state["modules"])
            model = wrapped.model
        else:
            model.restore_trainable(state["modules"])
        model.eval().requires_grad_(False)
        params = dict(model.named_parameters())
        check(not any(p.requires_grad for p in params.values()), "Model not frozen")
        check(len(state["modules"]) == (44 if label == "L15" else 236), "Incomplete learned state")
        for name, tensor in state["modules"].items():
            check(torch.equal(params[name].detach().cpu(), tensor), name)
        print("Weights verified", label, resources.sample(), flush=True)
        with torch.inference_mode():
            for task in TASKS:
                print("Starting", label, task, flush=True)
                if task == "asl":
                    eb.asl("D", model, tok, resources)
                else:
                    eval_tasks.evaluate(task, "D", model, tok, resources)
                doc = read(OUT / f"{label}_{task}.json")
                check(doc["results"].keys() == read(BASE / f"D_{task}.json")["results"].keys(), "IDs")
                if task == "asl":
                    logged = {str(r["index"]): r["text"] for r in state["predictions"]}
                    same = sum(r["text"] == logged[k] for k, r in doc["results"].items())
                    print("Replay matches", same, "/", len(doc["results"]), flush=True)
        print("Finished", label, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=LABELS + ("metrics",))
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    if args.stage == "metrics":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        import eval_metrics
        eval_metrics.OUT = OUT
        eval_metrics.captions(LABELS)
        eval_metrics.semantic(LABELS)
    else:
        run(args.stage, args.folder)
