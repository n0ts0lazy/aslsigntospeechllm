"""Audit the stored full validation translations separately from the independent benchmarks."""

import os

os.environ.update(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="-1",
    HF_HUB_OFFLINE="1",
)
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from epoch_bleurt import commits, publish, validate_predictions
from eval_adapted import BASE, LABELS, OUT, check, load_state, read, sha, sources
from eval_adapted_stats import avg, resample, translations
from storage_paths import SELECTION
from train_data import Row
from translation_checks import repeated, summarize


def audit(folder):
    src = sources(folder)
    panel = set(read(BASE / "D_asl.json")["results"])
    manifest = SELECTION / "sentences_val.jsonl"
    rows = [json.loads(x) for x in manifest.read_bytes().splitlines()]
    counts = Counter(r["dataset"] for r in rows)
    check(counts == {"how2sign": 1739, "openasl": 223}, "Validation split")
    selected = [
        Row("sentences", "val", i, r, r["text"].strip()) for i, r in enumerate(rows)
    ]
    meta = {
        "selection_sha256": sha(manifest),
        "examples": len(rows),
        "sources": {
            d: len({r["source"] for r in rows if r["dataset"] == d}) for d in counts
        },
    }
    docs, semantic, scores, history = {}, {}, {}, {}
    for s in LABELS:
        path, h, signature, step = src[s]
        state = load_state(src[s])
        check(
            state["spec"]["files"]["sentences_val.jsonl"] == meta["selection_sha256"],
            "Validation SHA",
        )
        if s == "L15":
            m = read(path.parent / "manifest.json")
            score_path = path.with_name("bleurt-" + path.stem + ".json")
        else:
            m = json.loads(next(row[-1] for row in commits(folder) if row[0] == 7))
            score_path = folder / "scores" / (path.stem + ".json")
        b = read(score_path)
        check(
            b["checkpoint"] == path.name
            and b["signature"] == signature
            and b["sha256"] == h
            and b["count"] == len(rows)
            and m["step"] == step,
            "BLEURT source",
        )
        by_id = validate_predictions(state["predictions"], rows, counts)
        overall = summarize(rows, by_id, 128, [])["overall"]
        docs[s] = {str(k): v for k, v in by_id.items()}
        semantic[s] = b["scores"]["items"]
        check(docs[s].keys() == semantic[s].keys(), "BLEURT item IDs")
        history[s] = {
            "checkpoint_sha256": h,
            "bleurt_sha256": sha(score_path),
            "diagnostics": overall,
            "grounding": m["grounding_panel"],
            "validation_loss": m["val_loss"],
            "translations": {k: v["text"] for k, v in docs[s].items() if k in panel},
        }
        scores[s] = {
            "chrf": m["chrf"],
            "bleu": m["bleu"],
            "bleurt": b["scores"]["mean"],
        }
        for d in counts:
            dom = m["domains"][d]
            scores[s].update(
                {
                    d + "_chrf": dom["chrf"],
                    d + "_bleu": dom["bleu"],
                    d + "_bleurt": b["scores"][d],
                }
            )
        del state
    draws = translations(selected, docs, semantic)
    w = resample([r["source"] for r in rows], [r["dataset"] for r in rows])
    for s in LABELS:
        for k, fn in (
            ("repeated", lambda r: repeated(r["text"])),
            ("capped", lambda r: r["tokens"] == 128),
        ):
            values = [fn(docs[s][str(i)]) for i in range(len(rows))]
            draws[s, k + "_pct"] = 100 * avg(w, values)
            scores[s][k + "_pct"] = 100 * sum(values) / len(rows)
    results = {}
    for k in scores["L15"]:
        for s in LABELS:
            check(abs(draws[s, k][0] - scores[s][k]) < 1e-7, f"Full validation {s} {k}")
        diff = draws["Q7", k] - draws["L15", k]
        results[k] = {
            "L15": scores["L15"][k],
            "Q7": scores["Q7"][k],
            "delta": diff[0],
            "ci95": np.quantile(diff[1:], [0.025, 0.975]).tolist(),
        }
    print(json.dumps(results, indent=1))
    publish(
        OUT / "validation_audit.json",
        {"meta": meta, "history": history, "results": results},
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
