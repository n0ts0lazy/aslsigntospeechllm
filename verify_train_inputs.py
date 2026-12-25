"""CPU-only checks of the pilot interface. No media, feature files or model execution."""
from collections import Counter
import itertools
import json
import os
import unicodedata

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import orjson
from accelerate import init_empty_weights
from safetensors import safe_open
from transformers import AutoTokenizer
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextConfig, Qwen3_5TextModel

from download_qwen import DEST
from storage_paths import SELECTION
from train_data import PROMPTS, TASKS, classifier, target_for
from train_vocab import load_map, prepare_vocab


def check_joint_structure():
    """Construct the pilot shape on the meta device without allocating model weights."""
    import torch
    from train_model import CachedModel, LoRA
    from train_vocab import TEXT_ROWS

    cfg = json.loads((prepare_vocab() / "config.json").read_bytes())
    text = Qwen3_5TextConfig(**cfg["text_config"])
    text._attn_implementation = "sdpa"
    with init_empty_weights(include_buffers=False):
        decoder = Qwen3_5TextModel(text)
        decoder.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        head = torch.nn.Linear(text.hidden_size, text.vocab_size, bias=False)
        model = CachedModel(decoder, head, cfg["image_token_id"], cfg["video_token_id"], text_rows=TEXT_ROWS)
    expected = {f"decoder.layers.{i}.self_attn.{proj}_proj"
                for i, kind in enumerate(text.layer_types) if kind == "full_attention"
                for proj in ("q", "v")}
    if len(expected) != 16 or {k for k, m in model.named_modules() if isinstance(m, LoRA)} != expected:
        raise ValueError("Unexpected LoRA placement on the pinned decoder")
    adapters = {f"{k}.{side}.weight" for k in expected for side in ("a", "b")}
    counts = Counter()
    for name, param in model.named_parameters():
        if not param.is_meta:
            raise ValueError("Unexpected materialized weight")
        group = "lora" if name in adapters else name.split(".")[0]
        if param.requires_grad != (group in ("spatial", "temporal", "lora")):
            raise ValueError(f"Incorrect freeze state for {name}")
        if param.requires_grad:
            counts[group] += param.numel()
    if set(counts) != {"spatial", "temporal", "lora"}:
        raise ValueError("Missing trainable group")
    return dict(**counts, total=sum(counts.values()), projections=len(expected))


def check_headers():
    config = Qwen3_5TextConfig(**json.loads((DEST / "config.json").read_bytes())["text_config"])
    with init_empty_weights(include_buffers=False):
        decoder = Qwen3_5TextModel(config)
    expected = {"model.language_model." + k: tuple(p.shape) for k, p in decoder.named_parameters()}
    expected["lm_head.weight"] = (config.vocab_size, config.hidden_size)
    files = json.loads((DEST / "model.safetensors.index.json").read_bytes())["weight_map"]
    for shard in sorted({files[k] for k in expected}):
        with safe_open(DEST / shard, framework="pt", device="cpu") as weights:
            for key in (k for k in expected if files[k] == shard):
                if tuple(weights.get_slice(key).get_shape()) != expected[key]:
                    raise ValueError(f"Checkpoint mismatch at {key}")
    return len(expected)


def check_targets():
    base = AutoTokenizer.from_pretrained(DEST, local_files_only=True)
    small = AutoTokenizer.from_pretrained(prepare_vocab(), local_files_only=True)
    ids = load_map().new_to_old
    special = set(small.all_special_ids)
    classes = classifier()
    stats = Counter()
    for task in TASKS:
        prompt = PROMPTS[task]
        if base.encode(prompt, add_special_tokens=False) != [
            ids[i] for i in small.encode(prompt, add_special_tokens=False)
        ]:
            raise ValueError(f"Prompt changed for {task}")
        with (SELECTION / f"{task}_train.jsonl").open("rb") as src:
            for lines in itertools.batched(src, 1024):
                records = list(map(orjson.loads, lines))
                texts = [target_for(task, row, classes) for row in records]
                left = base.backend_tokenizer.encode_batch_fast(texts, add_special_tokens=False)
                right = small.backend_tokenizer.encode_batch_fast(texts, add_special_tokens=False)
                for text, a, b in zip(texts, left, right, strict=True):
                    if not b.ids or special.intersection(b.ids) or [ids[i] for i in b.ids] != a.ids:
                        raise ValueError(f"Target mismatch at {task} row {stats[task]+1}")
                    if small.backend_tokenizer.decode(b.ids, skip_special_tokens=False) != unicodedata.normalize("NFC", text):
                        raise ValueError(f"Decode mismatch at {task} row {stats[task]+1}")
                    stats[task] += 1
                    stats["tokens"] += len(b.ids)
    return dict(stats)


if __name__ == "__main__":
    print(json.dumps(dict(tensor_headers=check_headers(), trainable=check_joint_structure(),
                          matched=check_targets()), indent=2))
