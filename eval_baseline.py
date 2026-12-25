"""Offline A-D comparisons. No optimizer, training journal writes or test references."""

import argparse
import collections
import hashlib
import json
import math
import os
import time

import torch
from filelock import FileLock

import qwen_runtime
import validation_cache as vc
from control import RUN
from download_qwen import DEST, REV
from train_data import Prompt, read_validation_clip, select
from train_model import load_model
from train_pilot import Resources, transfer, translation_scores
from train_vocab import ORIGINAL_SIZE, VOCAB_DIR, VocabMap, load_map

OUT = RUN / "evaluation"
SEED = 42


class EvaluationDevice(Resources):
    """Use the OS allocator for baseline measurements."""

    def __init__(self):
        import pynvml as nv

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA is required")
        nv.nvmlInit()
        self.nv, self.handle = nv, nv.nvmlDeviceGetHandleByIndex(0)

    def check(self):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device unavailable")


def sha(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


class Report:
    """Publish each scored item atomically so a long CPU-offloaded run can resume."""

    def __init__(self, stage, task, spec, resources):
        self.path = OUT / f"{stage}_{task}.json"
        self.resources = resources
        self.data = dict(stage=stage, task=task, revision=REV, seed=SEED, spec=spec, results={})
        if self.path.exists():
            prior = json.loads(self.path.read_text(encoding="utf8"))
            if any(prior[k] != v for k, v in self.data.items() if k != "results"):
                raise ValueError(f"Different benchmark inputs for {self.path}")
            self.data = prior
        self.items = self.data["results"]

    def save(self, summary=None):
        if summary is not None:
            self.data["scores"] = summary
        vc.write_json(self.path, self.data)

    def record(self, item, start, **result):
        torch.cuda.synchronize()
        self.resources.check()
        self.items[item] = dict(**result, seconds=time.perf_counter() - start)
        self.data["hardware"] = self.resources.sample()
        self.save()
        if len(self.items) == 1 or len(self.items) % 8 == 0:
            print(
                self.path.stem,
                len(self.items),
                "items",
                round(sum(x["seconds"] for x in self.items.values()), 1),
                "seconds",
                flush=True,
            )


def build(stage, resources):
    from transformers import AutoTokenizer

    full = stage in ("A", "B")
    tok = AutoTokenizer.from_pretrained(DEST if full else VOCAB_DIR, local_files_only=True)
    ids = tuple(range(ORIGINAL_SIZE))
    vocab = VocabMap(ids, ids) if full else load_map()
    torch.manual_seed(SEED)
    model = (
        load_model(
            vocab,
            guard=resources.check,
            original_bf16=stage == "A",
            evaluation=True,
            allowed_rows=len(tok) if full else None,
        )
        .eval()
        .requires_grad_(False)
    )
    if model.text_rows != len(tok) or model.decoder.embed_tokens.weight.size(0) != len(
        vocab.new_to_old
    ):
        raise ValueError("Vocabulary mismatch")
    qwen_runtime.configure_decoder("fused")
    if stage != "A":
        model.decoder.embed_tokens.cuda()
    else:
        torch.set_num_threads(10)
    if any(p.requires_grad for p in model.parameters()):
        raise RuntimeError("Evaluation must be frozen")
    print("Loaded", stage, len(tok), resources.sample(), flush=True)
    return model, tok


def asl(stage, model, tok, resources):
    import vision_features as vf

    root = vc.validated_folder(vf.OUT / vf.signature())
    rows = select("val", SEED)
    prompt = Prompt(tok)
    spec = dict(
        mode="greedy",
        max_new=128,
        batch=1,
        cache=root.name,
        inputs=sha([(r.index, r.record["sha256"], r.target) for r in rows]),
        count=len(rows),
    )
    report = Report(stage, "asl", spec, resources)
    pairs = collections.defaultdict(list)
    for row in rows:
        key = str(row.index)
        if key not in report.items:
            resources.check()
            start = time.perf_counter()
            clip = read_validation_clip(root, row)
            batch = transfer(prompt.batch([clip], with_target=False))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ids = model.generate(
                    **batch,
                    eos_token_id=prompt.stops,
                    max_new_tokens=spec["max_new"],
                    bypass=stage != "D",
                    guard=resources.check,
                )
            torch.cuda.synchronize()
            generate_s = time.perf_counter() - start
            with torch.autocast("cuda", dtype=torch.bfloat16):
                supervised = transfer(prompt.batch([clip]))
                logits, targets = model.target_logits(**supervised, bypass=stage != "D")
                loss = torch.nn.functional.cross_entropy(
                    logits.float(), targets, reduction="sum"
                ).item()
            if not math.isfinite(loss):
                raise ValueError("Nonfinite loss")
            text = tok.decode(ids, skip_special_tokens=True)
            report.record(
                key,
                start,
                domain=row.source,
                text=text,
                tokens=len(ids),
                generate_s=generate_s,
                digest=hashlib.sha256(str(ids).encode()).hexdigest(),
                nll=loss,
                targets=len(targets),
                utf8_bytes=len(row.target.encode("utf8")),
            )
            del logits, targets, batch, supervised
        pairs[row.source].append((report.items[key]["text"], row.target))
    result = translation_scores(pairs)
    items = list(report.items.values())
    result.update(
        capped=sum(x["tokens"] == spec["max_new"] for x in items),
        tokens=sum(x["tokens"] for x in items),
        generation_s=sum(x["generate_s"] for x in items),
        val_loss=sum(x["nll"] for x in items) / sum(x["targets"] for x in items),
    )
    report.save(result)
    print(stage, "ASL", result, flush=True)


def main(stage, tasks):
    os.environ["HF_HUB_OFFLINE"] = "1"
    OUT.mkdir(parents=True, exist_ok=True)
    with (
        FileLock(RUN / "cache.lock", timeout=0),
        FileLock(RUN / "train.lock", timeout=0),
        torch.no_grad(),
    ):
        qwen_runtime.activate("fused")
        import vision_features  # noqa: F401 -- also initializes CPU and vision threading

        resources = EvaluationDevice()
        if any(t in tasks for t in ("tempcompass", "vatex", "videohallucer")):
            import eval_video

            eval_video.prepare(tasks, resources)
        model, tok = build(stage, resources)
        with torch.inference_mode():
            for task in tasks:
                if task == "asl":
                    asl(stage, model, tok, resources)
                else:
                    from eval_tasks import evaluate

                    evaluate(task, stage, model, tok, resources)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=list("ABCD"))
    p.add_argument(
        "tasks",
        nargs="+",
        choices=(
            "asl",
            "arc",
            "hellaswag",
            "wikitext",
            "words",
            "tempcompass",
            "vatex",
            "videohallucer",
        ),
    )
    args = p.parse_args()
    main(args.stage, args.tasks)
