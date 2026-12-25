"""Local reference-only scoring after inference, independent of the model environment."""

import argparse
import collections
import hashlib
import json
import math
import os
import sys
from pathlib import Path

from eval_prepare import PANELS, SUITE

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs/evaluation"


def save(stage, name, data, result):
    digest = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    path = OUT / f"{stage}_{name}.json"
    path.write_text(
        json.dumps(dict(digest=digest, scores=result), indent=2, allow_nan=False), encoding="utf8"
    )
    print(stage, name, {k: v for k, v in result.items() if k != "items"}, flush=True)


def captions(stages):
    sys.path.insert(0, str(SUITE))
    os.environ["PATH"] = (
        str(ROOT / ".cache/eval-java/jdk4py/java-runtime/bin") + os.pathsep + os.environ["PATH"]
    )
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.meteor.meteor import Meteor
    from pycocoevalcap.rouge.rouge import Rouge
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    rows = json.loads((PANELS / "vatex.json").read_bytes())
    ptb = PTBTokenizer()
    refs = ptb.tokenize({r["id"]: [{"caption": s} for s in r["refs"]] for r in rows})
    scorers = [Bleu(4), Cider(), Rouge(), Meteor()]
    for stage in stages:
        data = json.loads((OUT / f"{stage}_vatex.json").read_bytes())["results"]
        if refs.keys() != data.keys():
            raise ValueError("VATEX item mismatch")
        hyp = ptb.tokenize({k: [{"caption": data[k]["text"]}] for k in refs})
        scores = {}
        for scorer in scorers:
            score, _ = scorer.compute_score(refs, hyp)
            if isinstance(score, list):
                scores.update({f"BLEU-{i + 1}": s for i, s in enumerate(score)})
            else:
                scores[scorer.method()] = score
        save(stage, "caption_metrics", data, scores)


def bleurt_scores(refs, docs, *, controls=None, progress=None):
    """Score saved translations, including a reference-as-hypothesis sanity check."""
    sys.path.insert(0, str(ROOT / ".cache/eval-bleurt"))
    import sentencepiece as sp
    import torch
    from bleurt_pytorch import BleurtConfig, BleurtForSequenceClassification
    from safetensors.torch import load_file

    torch.set_num_threads(5)
    base = ROOT / ".cache/eval-models/BLEURT-20-pt"
    tokenizer = sp.SentencePieceProcessor(model_file=str(base / "spm.model"))
    with torch.device("meta"):
        model = BleurtForSequenceClassification(
            BleurtConfig.from_pretrained(base, local_files_only=True)
        )
    weights = load_file(base / "model.safetensors")
    weights["bleurt.embeddings.position_ids"] = torch.arange(512)[None, :]
    model.load_state_dict(weights, strict=True, assign=True)
    model.bleurt.embeddings.token_type_ids = torch.zeros(1, 512, dtype=torch.long)
    model.eval().requires_grad_(False)
    if any(b.is_meta for b in model.buffers()):
        raise ValueError("Uninitialized evaluator buffer")
    controls = refs if controls is None else controls
    cls, sep = [tokenizer.piece_to_id(s) for s in ("[CLS]", "[SEP]")]
    pairs = {}
    for data in docs.values():
        if refs.keys() != data.keys():
            raise ValueError("ASL item mismatch")
        for k, item in data.items():
            for hyp in ([item["text"], refs[k]] if k in controls else [item["text"]]):
                a, b = tokenizer.encode(refs[k]), tokenizer.encode(hyp)
                while len(a) + len(b) > 509:
                    (a if len(a) > len(b) else b).pop()
                pairs[k, hyp] = (
                    [cls] + a + [sep] + b + [sep],
                    [0] * (len(a) + 2) + [1] * (len(b) + 1),
                )
    keys = sorted(pairs, key=lambda k: len(pairs[k][0]))
    values = {}
    with torch.inference_mode():
        for i in range(0, len(keys), 8):
            group = keys[i : i + 8]
            n = max(len(pairs[k][0]) for k in group)

            def tensor(j, group=group, n=n):
                return torch.tensor([pairs[k][j] + [0] * (n - len(pairs[k][j])) for k in group])

            x = tensor(0)
            results = (
                model(input_ids=x, token_type_ids=tensor(1), attention_mask=x.ne(0).long())
                .logits.flatten()
                .tolist()
            )
            values.update(zip(group, results, strict=True))
            if progress and (i % 128 == 0 or i + len(group) == len(keys)):
                progress(i + len(group), len(keys))
    reference_mean = sum(values[k, refs[k]] for k in controls) / len(controls)
    if not math.isfinite(reference_mean):
        raise ValueError("Invalid BLEURT reference control")
    print("Identity reference check", reference_mean, flush=True)
    reports = {}
    for stage, data in docs.items():
        scores = {k: values[k, item["text"]] for k, item in data.items()}
        domains = collections.defaultdict(list)
        for k, v in scores.items():
            domains[data[k]["domain"]].append(v)
        if (
            not all(math.isfinite(v) for v in scores.values())
            or sum(scores.values()) / len(scores) >= reference_mean
        ):
            raise ValueError("Semantic metric control failed")
        result = {key: sum(v) / len(v) for key, v in domains.items()}
        reports[stage] = dict(mean=sum(result.values()) / len(result), **result, items=scores)
    return reports


def semantic(stages):
    from train_data import select

    refs = {str(r.index): r.target for r in select("val", 42)}
    docs = {s: json.loads((OUT / f"{s}_asl.json").read_bytes())["results"] for s in stages}
    for stage, scores in bleurt_scores(refs, docs).items():
        save(stage, "bleurt", docs[stage], scores)


if __name__ == "__main__":
    os.environ.update(CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("captions", "semantic"))
    parser.add_argument("stages", nargs="+", choices=list("ABCD"))
    args = parser.parse_args()
    (semantic if args.mode == "semantic" else captions)(args.stages)
