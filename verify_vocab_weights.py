"""Read-only CPU preflight for both Qwen vocabulary tables. No model or media load."""
import hashlib
import json
import os
import time

import psutil
from safetensors import safe_open
import torch

from download_qwen import DEST, REV
from train_model import _compact_rows
from train_vocab import ORIGINAL_SIZE, SIZE, TEXT_ROWS, VOCAB_DIR, load_map

TABLES = ("model.language_model.embed_tokens.weight", "lm_head.weight")


def read(path):
    return json.loads(path.read_bytes())


def check_bundle():
    mapping = load_map()  # Independently pinned digest of the training-only selection.
    if (mapping != load_map(VOCAB_DIR / "new_to_old.json")
            or mapping.old_to_new != tuple(read(VOCAB_DIR / "old_to_new.json"))
            or len(mapping.new_to_old) != SIZE
            or mapping.old_to_new.count(-1) != ORIGINAL_SIZE - SIZE
            or any(mapping.compact(old) != new for new, old in enumerate(mapping.new_to_old))):
        raise ValueError("Invalid compact vocabulary or inverse map")

    full, small = (read(folder / "config.json") for folder in (DEST, VOCAB_DIR))
    if (full["tie_word_embeddings"] or small["tie_word_embeddings"]
            or full["text_config"]["vocab_size"] != ORIGINAL_SIZE
            or small["text_config"]["vocab_size"] != SIZE
            or full["text_config"]["hidden_size"] != small["text_config"]["hidden_size"]):
        raise ValueError("Unexpected vocabulary table dimensions or tied weights")
    for field in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
        if mapping.compact(full[field]) != small[field]:
            raise ValueError(f"Incorrect marker {field}")

    # Original tokenizer.json omits some configured additions, so use tokenizer_config for those.
    original = read(DEST / "tokenizer.json")["model"]["vocab"]
    compact = read(VOCAB_DIR / "tokenizer.json")
    base = compact["model"]["vocab"]
    if base != {s: mapping.compact(i) for s, i in original.items() if mapping.old_to_new[i] >= 0}:
        raise ValueError("Token to weight row mismatch")
    added = read(DEST / "tokenizer_config.json")["added_tokens_decoder"]
    remapped = {str(mapping.compact(int(i))): item for i, item in added.items()}
    if (read(VOCAB_DIR / "tokenizer_config.json")["added_tokens_decoder"] != remapped
            or compact["added_tokens"] != [dict(item, id=int(i)) for i, item in remapped.items()]
            or set(base.values()).union(map(int, remapped)) != set(range(TEXT_ROWS))):
        raise ValueError("Added token or reserved row mismatch")
    gen = read(VOCAB_DIR / "generation_config.json")
    eos = mapping.compact(full["text_config"]["eos_token_id"])
    if (small["text_config"]["eos_token_id"] != eos or gen["eos_token_id"] != eos
            or gen["pad_token_id"] != eos or gen["suppress_tokens"] != list(range(TEXT_ROWS, SIZE))):
        raise ValueError("EOS, padding or reserved token suppression mismatch")
    return mapping, full["text_config"]["hidden_size"], len(added)


def memory_guard():
    if psutil.virtual_memory().available < 21 * 2**30:
        raise MemoryError("Insufficient headroom above the 20 GiB RAM reserve")


@torch.inference_mode()
def check_table(source, mapping, width, *, chunk=4096, delay=0.0):
    """Compare the real loader's gather against direct CPU indexing in original ID order."""
    if (source.device.type != "cpu" or source.dtype != torch.bfloat16
            or source.shape != (len(mapping.old_to_new), width)):
        raise ValueError("Expected the original CPU BF16 vocabulary table")
    # The default chunk spans two internal loader blocks. Never retain a compact matrix.
    source_bits = source.view(torch.int16).numpy()
    digest = hashlib.sha256()
    for start in range(0, len(mapping.new_to_old), chunk):
        memory_guard()
        ids = torch.tensor(mapping.new_to_old[start:start+chunk], dtype=torch.long)
        gathered = _compact_rows(source, ids, "cpu")
        if gathered.dtype != torch.bfloat16 or gathered.shape != (len(ids), width):
            raise ValueError("Unexpected gathered table representation")
        actual = gathered.view(torch.int16).numpy()
        expected = source_bits[ids.numpy()]
        # Comparing raw bits includes signed zero. Reject even matching NaNs and infinities.
        equal = (actual == expected).all(axis=1)
        if not equal.all():
            i = int(equal.argmin())
            raise ValueError(f"Mismatch at compact row {start+i}, original {ids[i].item()}")
        if ((actual & 0x7F80) == 0x7F80).any():
            raise ValueError(f"Non-finite BF16 value in block starting at {start}")
        digest.update(actual)
        del actual, expected, gathered
        if delay:
            time.sleep(delay)
    return digest.hexdigest()


def verify():
    memory_guard()
    record = read(DEST.parent / "verified.json")
    if record["revision"] != REV or read(VOCAB_DIR / "manifest.json")["revision"] != REV:
        raise ValueError("Wrong Qwen revision")
    sizes = {item["rfilename"]: item["size"] for item in record["files"]}
    mapping, width, added = check_bundle()
    index = read(DEST / "model.safetensors.index.json")["weight_map"]
    hashes = {}
    for name in TABLES:
        shard = DEST / index[name]
        if shard.stat().st_size != sizes[shard.name]:
            raise ValueError(f"Wrong shard size for {name}")
        with safe_open(shard, framework="pt", device="cpu") as f:
            # One memory-mapped source at a time. Yield between blocks for concurrent disk users.
            hashes[name] = check_table(f.get_tensor(name), mapping, width, delay=.25)
    if len(set(hashes.values())) != len(TABLES):
        raise ValueError("Expected distinct untied tables")
    return dict(revision=REV, rows_per_table=SIZE, width=width, configured_additions=added,
                suppressed=SIZE-TEXT_ROWS, omitted=ORIGINAL_SIZE-SIZE, compact_bf16_sha256=hashes)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if os.name == "nt":
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    from control import RUN
    from validation_cache import write_json
    report = verify()
    folder = RUN / "preflight"
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "vocab_weights.json", report)
    print(json.dumps(report, indent=2))
