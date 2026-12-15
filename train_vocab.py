"""Offline Qwen3.5 tokenizer, processor and generation metadata. Never writes weights."""
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from download_qwen import DEST, ROOT, REV

ORIGINAL_SIZE = 248320
SIZE = 147456
TEXT_ROWS = SIZE - 243  # Includes 33 configured tokens. Remaining rows are reserved.
MAP_PATH = ROOT / ".cache/vocabulary/new_to_old_147456.json"
MAP_SHA256 = "4e1eb1168a2024cdc8112c51ab6fb0beeda02dd7c18b5fbde81e5997551f6c8d"
VOCAB_DIR = ROOT / "models/vocab-147456"
SOURCES = ("tokenizer.json", "tokenizer_config.json", "config.json",
           "preprocessor_config.json", "video_preprocessor_config.json")
OUTPUTS = (*SOURCES, "merges.txt", "vocab.json", "generation_config.json",
           "chat_template.jinja", "new_to_old.json", "old_to_new.json")


@dataclass(frozen=True)
class VocabMap:
    new_to_old: tuple[int, ...]
    old_to_new: tuple[int, ...]

    def compact(self, old):
        if type(old) is not int or not 0 <= old < len(self.old_to_new) or self.old_to_new[old] < 0:
            raise ValueError(f"Invalid or omitted original token ID {old!r}")
        return self.old_to_new[old]

    def original(self, new):
        if type(new) is not int or not 0 <= new < len(self.new_to_old):
            raise ValueError(f"Invalid compact token ID {new!r}")
        return self.new_to_old[new]


def load_map(path=MAP_PATH):
    """Require the exact training-only selection produced by audit_vocab.py."""
    raw = Path(path).read_bytes()
    if sha256(raw).hexdigest() != MAP_SHA256:
        raise ValueError("Vocabulary selection differs from the frozen audit")
    rows = tuple(json.loads(raw))
    reverse = [-1] * ORIGINAL_SIZE
    for new, old in enumerate(rows):
        reverse[old] = new
    return VocabMap(rows, tuple(reverse))


def gather_rows(weight, mapping=None):
    """Gather one untied matrix before initialization of optimizer or adapters."""
    import torch
    mapping = mapping or load_map()
    if weight.ndim != 2 or weight.shape[0] != len(mapping.old_to_new):
        raise ValueError("Expected original vocabulary rows, never compact twice")
    return weight.index_select(0, torch.tensor(mapping.new_to_old, device=weight.device))


def remap_metadata(data, mapping):
    """Translate original HF metadata. Keep non-token fields such as lengths unchanged."""
    def ids(value):
        if isinstance(value, (tuple, list)):
            return [ids(x) for x in value]
        return None if value is None else mapping.compact(value)

    result = {}
    for key, value in data.items():
        if key == "vocab_size":
            if value != len(mapping.old_to_new):
                raise ValueError("Expected original vocabulary size")
            value = len(mapping.new_to_old)
        elif key == "added_tokens_decoder":
            value = {str(mapping.compact(int(i))): token for i, token in value.items()}
        elif key == "forced_decoder_ids" and value is not None:
            value = [[pos, ids(token)] for pos, token in value]
        elif key == "sequence_bias" and value:
            if isinstance(value, dict):
                value = {tuple(ids(seq)): bias for seq, bias in value.items()}
            else:
                value = [[ids(seq), bias] for seq, bias in value]
        elif key.endswith(("_token_id", "_token_ids")) or key in {
            "token_id", "token_ids", "bad_words_ids", "force_words_ids", "stop_ids",
            "suppress_tokens", "begin_suppress_tokens", "pad_id", "eos_id", "bos_id",
        }:
            value = ids(value)
        elif isinstance(value, dict):
            value = remap_metadata(value, mapping)
        result[key] = value
    return result


def _read(path):
    return json.loads(path.read_bytes())


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")


def _build(folder, mapping):
    tokenizer = _read(DEST / "tokenizer.json")
    model = tokenizer["model"]
    old = model["vocab"]
    vocab = {s: mapping.compact(i) for s, i in old.items() if mapping.old_to_new[i] >= 0}
    merges = []
    for pair in model["merges"]:
        a, b = pair.split(" ")
        if a + b in vocab:
            if a not in vocab or b not in vocab:
                raise ValueError(f"Missing merge parent for {pair!r}")
            merges.append(pair)
    model.update(vocab=vocab, merges=merges)
    for name in SOURCES[1:]:
        config = remap_metadata(_read(DEST / name), mapping)
        _write(folder / name, config)
    settings = _read(folder / "tokenizer_config.json")
    # The original tokenizer.json only carries 22 of the 33 configured additions.
    added = settings["added_tokens_decoder"]
    if list(map(int, added)) != list(range(len(vocab), TEXT_ROWS)):
        raise ValueError("Unexpected special or reserved rows")
    tokenizer["added_tokens"] = [dict(token, id=int(i)) for i, token in added.items()]
    _write(folder / "tokenizer.json", tokenizer)
    _write(folder / "vocab.json", vocab)
    (folder / "merges.txt").write_text("\n".join(merges) + "\n", encoding="utf8", newline="\n")
    (folder / "chat_template.jinja").write_text(settings["chat_template"], encoding="utf8", newline="\n")

    # This Base revision has no generation_config.json. EOS and pad both use endoftext.
    eos = _read(folder / "config.json")["text_config"]["eos_token_id"]
    if added[str(eos)]["content"] != settings["pad_token"] or settings["pad_token"] != settings["eos_token"]:
        raise ValueError("Unexpected Qwen Base pad/EOS metadata")
    _write(folder / "generation_config.json", dict(eos_token_id=eos, pad_token_id=eos,
                                                   suppress_tokens=list(range(TEXT_ROWS, SIZE))))
    _write(folder / "new_to_old.json", mapping.new_to_old)
    _write(folder / "old_to_new.json", mapping.old_to_new)


def _hashes(folder, names):
    return {name: sha256((folder / name).read_bytes()).hexdigest() for name in names}


def prepare_vocab():
    """Publish a weight-free local HF directory atomically. Fail closed on stale files."""
    mapping = load_map()
    sources = _hashes(DEST, SOURCES)
    if sources["tokenizer.json"] != "fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927":
        raise ValueError("Wrong tokenizer for the frozen map")
    metadata = dict(schema=1, revision=REV, map_sha256=MAP_SHA256, sources=sources)
    if not VOCAB_DIR.exists():
        with TemporaryDirectory(dir=VOCAB_DIR.parent) as tmp:
            stage = Path(tmp) / "bundle"
            stage.mkdir()
            _build(stage, mapping)
            _write(stage / "manifest.json", dict(metadata, files=_hashes(stage, OUTPUTS)))
            try:
                stage.rename(VOCAB_DIR)
            except FileExistsError:
                pass  # A concurrent creator won. Check its bundle below.
    if _read(VOCAB_DIR / "manifest.json") != dict(metadata, files=_hashes(VOCAB_DIR, OUTPUTS)):
        raise ValueError(f"Stale or damaged tokenizer bundle in {VOCAB_DIR}")
    return VOCAB_DIR


if __name__ == "__main__":
    print(prepare_vocab())
