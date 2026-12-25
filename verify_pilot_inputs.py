"""Read-only CPU check of the fixed pilot caches, prompts and supervision masks."""
from collections import Counter, defaultdict
from dataclasses import replace
import json
import math
import os
import unicodedata

if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                      MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

import psutil

import validation_cache as vc
from control import RUN
from storage_paths import FEATURES, SELECTION
from train_vocab import VOCAB_DIR, TEXT_ROWS, prepare_vocab


def memory_check():
    if psutil.virtual_memory().available < 22 * 2**30:
        raise MemoryError("Insufficient headroom above the 20 GiB RAM reserve")


def cache_roots(signature):
    """Only inspect completed train and validation stores. Never acquire the worker lock."""
    from train_data import BLOCK, TASKS
    training = FEATURES / signature
    snapshot = vc.train_snapshot()
    vc.verify_training(snapshot, {"training": str(training)})
    total = 0
    for task in TASKS:
        with (SELECTION / f"{task}_train.jsonl").open("rb") as f:
            count = sum(1 for _ in f)
        total += count
        for i in range(math.ceil(count / BLOCK)):
            path = training / f"{task}-{i:06}.safetensors"
            if not path.is_file():
                raise RuntimeError(f"Missing training shard {path.name}")
    if total != snapshot["total"]:
        raise RuntimeError("Training count differs from the signed manifests")
    return {"train": training, "val": vc.validated_folder(training)}


def check_clip(prompt, clip):
    """Exercise the exact training and generation collator paths on a single clip."""
    if clip.row.split not in ("train", "val"):
        raise ValueError("Pilot input must be train or val")
    if clip.features.device.type != "cpu" or not clip.features.any():
        raise ValueError("Expected nonzero CPU features")
    # Blanking the answer also catches any accidental answer dependency in the prompt.
    clean = replace(clip, row=replace(clip.row, target=""))
    generation = prompt.batch([clean], with_target=False)
    supervised = prompt.batch([clip])
    prefix = generation["input_ids"][0].tolist()
    answer = prompt.tok.encode(clip.row.target, add_special_tokens=False)
    if (not answer or prompt.eos in answer or
            prompt.tok.decode(answer, clean_up_tokenization_spaces=False) !=
            unicodedata.normalize("NFC", clip.row.target)):
        raise ValueError("Target tokenizer round trip failed")
    answer = [*answer, prompt.eos]
    tokens = prefix + answer
    if ("labels" in generation or supervised["input_ids"].tolist() != [tokens]
            or min(tokens) < 0 or max(tokens) >= TEXT_ROWS):
        raise ValueError("Generation prompt or token range mismatch")
    if supervised["labels"].tolist() != [[-100] * len(prefix) + answer]:
        raise ValueError("Expected supervision only for the answer and EOS")
    for batch, length in ((generation, len(prefix)), (supervised, len(tokens))):
        positions = batch["position_ids"]
        if (batch["grids"] != [clip.grid] or batch["features"][0] is not clip.features
                or batch["attention_mask"].tolist() != [[1] * length]
                or positions.shape != (4, 1, length)
                or positions[0, 0].tolist() != list(range(length))):
            raise ValueError("Grid, features, mask or positions mismatch")
    if not generation["position_ids"].equal(supervised["position_ids"][:, :, :len(prefix)]):
        raise ValueError("Prompt positions depend on the answer")
    pad, other = ((prompt.image, prompt.video) if clip.row.task == "alphabet"
                  else (prompt.video, prompt.image))
    start = prompt.tok.convert_tokens_to_ids("<|vision_start|>")
    end = prompt.tok.convert_tokens_to_ids("<|vision_end|>")
    block = [start] + [pad] * 49 + [end]
    if (other in prefix or prefix.count(pad) != len(clip.features)
            or prefix.count(start) != clip.grid[0] or prefix.count(end) != clip.grid[0]
            or any(prefix[i:i+len(block)] != block for i, token in enumerate(prefix) if token == start)):
        raise ValueError("Incorrect merged visual placeholders")
    return dict(task=clip.row.task, index=clip.row.index, span_s=clip.times[-1],
                feature_bytes=clip.features.nbytes, visual=len(clip.features), prompt=len(prefix),
                target_eos=len(answer), sequence=len(tokens))


def summarize(rows):
    def lengths(key):
        values = sorted(r[key] for r in rows)
        return dict(mean=round(sum(values)/len(rows), 3),
                    p95=round(values[math.ceil(.95*len(rows))-1], 3), max=round(values[-1], 3))
    return dict(count=len(rows), feature_bytes=sum(r["feature_bytes"] for r in rows),
                longest=max(rows, key=lambda r: r["sequence"]),
                **{k: lengths(k) for k in ("span_s", "visual", "prompt", "target_eos", "sequence")})


def verify():
    memory_check()
    import torch
    from transformers import AutoTokenizer
    import vision_features as vf
    from train_data import PILOT, VALIDATION, Prompt, pilot, read_clip, read_validation_clip
    from train_pilot import Settings
    torch.set_num_threads(1)
    roots = cache_roots(vf.signature())
    if not (VOCAB_DIR / "manifest.json").is_file():
        raise RuntimeError("Existing pilot vocabulary required")
    tokenizer = AutoTokenizer.from_pretrained(prepare_vocab(), local_files_only=True)
    prompt = Prompt(tokenizer)
    cfg = Settings()
    memory_check()
    training, validation = pilot(cfg.seed)
    report = dict(seed=cfg.seed, signatures={key: path.name for key, path in roots.items()})
    for split, rows, counts, read in (("train", training, PILOT, read_clip),
                                      ("val", validation, VALIDATION, read_validation_clip)):
        if (Counter(r.source for r in rows) != counts
                or len({(r.task, r.index) for r in rows}) != len(rows)):
            raise ValueError("Unexpected pilot selection")
        by_source = defaultdict(list)
        for row in sorted(rows, key=lambda r: (r.task, r.index)):
            memory_check()
            if row.split != split or row.record.get("split", split) != split:
                raise ValueError("Unexpected pilot split")
            try:
                stats = check_clip(prompt, read(roots[split], row))
            except Exception as exc:
                raise RuntimeError(f"Failed at {row.task}_{split} index {row.index}") from exc
            by_source[row.source].append(stats)
        all_rows = [r for group in by_source.values() for r in group]
        report[split] = dict(**summarize(all_rows), sources={k: summarize(v) for k, v in by_source.items()})
    return report


if __name__ == "__main__":
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    else:
        os.nice(5)
    result = verify()
    folder = RUN / "preflight"
    folder.mkdir(exist_ok=True, parents=True)
    vc.write_json(folder / "pilot_inputs.json", result)
    print(json.dumps({k: {field: value for field, value in result[k].items() if field != "sources"}
                      for k in ("train", "val")}, indent=2))
