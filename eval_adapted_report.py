"""Build a verified comparison of the two adapters and the original four controls."""

import os

os.environ.update(
    CUDA_VISIBLE_DEVICES="-1",
    HF_HUB_OFFLINE="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
)
import csv
import io
import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

import markdown
import numpy as np

import eval_report as er
from eval_adapted import (
    BASE,
    LABELS,
    OUT,
    ROOT,
    TASKS,
    baseline,
    check,
    read,
    sha,
    sources,
)
from eval_adapted_stats import N, samples
from train_vocab import MAP_PATH, MAP_SHA256, VOCAB_DIR
from translation_checks import repeated

STAGES = (*"ABCD", *LABELS)
PAIRS = [(s, r) for s in LABELS for r in "ABCD"] + [("Q7", "L15")]
MAIN = [
    ("arc", "acc_norm_pct", "ARC-Challenge · normalized %", 299, 2),
    ("hellaswag", "acc_norm_pct", "HellaSwag · normalized %", 256, 2),
    ("wikitext", "bits_per_byte", "WikiText-2 · bits per byte ↓", 60, 5),
    ("tempcompass", "accuracy_pct", "TempCompass · strict %", 80, 2),
    ("videohallucer", "paired_pct", "VideoHallucer · both correct %", 40, 2),
    ("vatex", "CIDEr", "VATEX · CIDEr", 32, 4),
    ("asl", "chrf", "ASL sentences · chrF", 32, 3),
    ("words", "accuracy_pct", "Isolated signs · exact %", 48, 2),
]


def store(name, text):
    path = OUT / name
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)
    check(path.read_text(encoding="utf8") == text.replace("\r\n", "\n"), name)


def csvfile(name, rows):
    f = io.StringIO()
    writer = csv.writer(f, lineterminator="\n")
    writer.writerows(rows)
    store(name, f.getvalue())


def interval(arrays, s, r, t, k):
    diff = arrays[s, t, k] - arrays[r, t, k]
    return (float(diff[0]), *np.quantile(diff[1:], [0.025, 0.975]).tolist())


def validate(folder):
    frozen = baseline()
    data, _ = er.load_results()
    src = sources(folder)
    full = read(OUT / "validation_audit.json")
    check(
        full["meta"]["selection_sha256"] == sha(er.SELECTION / "sentences_val.jsonl"),
        "Full validation",
    )
    for s in LABELS:
        checkpoint, digest, signature, step = src[s]
        check(
            sha(checkpoint) == full["history"][s]["checkpoint_sha256"] == digest,
            "Weight digests",
        )
        for t in (*TASKS, "bleurt", "caption_metrics"):
            doc = data[s, t] = read(OUT / f"{s}_{t}.json")
            check(doc["scores"] and er.digest(doc), "Missing or nonfinite scores")
            if t in TASKS:
                check(
                    (doc["stage"], doc["task"], doc["revision"], doc["seed"])
                    == (s, t, frozen["revision"], 42),
                    "Run identity",
                )
                base = data["A", t]
                w = doc["weights"]
                check(
                    (
                        w["sha256"],
                        w["signature"],
                        w["step"],
                        w["checkpoint"],
                        w["parent"],
                        w["tensors"],
                    )
                    == (
                        digest,
                        signature,
                        step,
                        checkpoint.name,
                        src["L15"][1],
                        44 if s == "L15" else 236,
                    ),
                    "Checkpoint binding",
                )
                check(
                    doc["spec"] == base["spec"]
                    and len(doc["results"]) == er.SIZES[t]
                    and doc["results"].keys() == base["results"].keys(),
                    t + " panel mismatch",
                )
            else:
                pred = data[s, "asl" if t == "bleurt" else "vatex"]["results"]
                check(doc["digest"] == er.digest(pred, True), "Metric binding")
                if t == "bleurt":
                    check(
                        doc["scores"]["items"].keys() == pred.keys(), "BLEURT coverage"
                    )
        replay = full["history"][s]["translations"]
        check(
            {k: r["text"] for k, r in data[s, "asl"]["results"].items()} == replay,
            s + " replay",
        )
    er.STAGES = STAGES
    rows = er.select("val", 42)
    er.verify_inputs(data, rows)
    words = [
        json.loads(row)
        for row in (er.SELECTION / "words_val.jsonl").read_bytes().splitlines()
    ]
    check(sha(MAP_PATH) == MAP_SHA256, "Compact vocabulary")
    return data, full, rows, words


def collect(data, words):
    scores = {s: er.collect(data, s) for s in STAGES}
    labels = {
        word["display"].strip().casefold() for word in er.classifier()["word_classes"]
    }
    wiki = read(er.PANELS / "wikitext.json")
    for s, values in scores.items():
        values["wikitext", "detokenized_bpb"] = sum(
            r["nll"] for r in data[s, "wikitext"]["results"].values()
        ) / (math.log(2) * sum(len(r["text"].encode()) for r in wiki))
        vals = data[s, "words"]["results"]
        groups = defaultdict(list)
        for k, r in vals.items():
            groups[words[int(k)]["word_id"]].append(r["correct"])
        values["words", "macro_accuracy_pct"] = 100 * mean(
            mean(v) for v in groups.values()
        )
        values["words", "unique_labels"] = len(groups)
        values["words", "unmapped"] = sum(
            r["text"].strip().casefold() not in labels for r in vals.values()
        )
        values["words", "correct"] = sum(r["correct"] for r in vals.values())
        values["words", "empty"] = sum(not r["text"] for r in vals.values())
        sent = data[s, "asl"]["results"].values()
        values["asl", "repeated"] = sum(repeated(x["text"]) for x in sent)
        check(
            sum(x["tokens"] == 128 for x in sent) == values["asl", "capped"],
            "Capped outputs",
        )
        check(
            abs(
                sum(x["nll"] for x in sent) / sum(x["targets"] for x in sent)
                - values["asl", "val_loss"]
            )
            < 1e-8,
            "Target loss",
        )
        for t in ("tempcompass", "videohallucer", "vatex"):
            results = data[s, t]["results"]
            check(
                sum(not x["text"] for x in results.values()) == values[t, "empty"],
                "Empty",
            )
            check(
                sum(
                    x["tokens"] == data[s, t]["spec"]["limit"] for x in results.values()
                )
                == values[t, "capped"],
                "Limit",
            )
            if t == "vatex":
                continue
            check(
                sum(x["choice"] is None for x in results.values())
                == values[t, "invalid"],
                "Unparsed",
            )
            panel = read(er.PANELS / (t + ".json"))
            cats = defaultdict(list)
            pairs = defaultdict(list)
            for row in panel:
                cat = row["category"]
                v = results[row["id"]]["correct"]
                cats[cat].append(v)
                if t == "videohallucer":
                    pairs[cat, row["id"].rsplit("_", 1)[0]].append(v)
            for cat, vv in cats.items():
                check(
                    abs(100 * mean(vv) - values[t, cat + "_pct"]) < 1e-7,
                    "Category accuracy",
                )
                if pairs:
                    values[t, cat + "_paired_pct"] = 100 * mean(
                        all(v) for (c, _), v in pairs.items() if c == cat
                    )
    return scores


def write_scores(scores, arrays):
    table = [["task", "metric", *STAGES, *(s + "_minus_" + r for s, r in PAIRS)]]
    ci = [
        [
            "task",
            "metric",
            "model",
            "reference",
            "model_score",
            "reference_score",
            "delta",
            "lower_95",
            "upper_95",
            "draws",
        ]
    ]
    for t, k in scores["A"]:
        table.append(
            [
                t,
                k,
                *(scores[s][t, k] for s in STAGES),
                *(scores[s][t, k] - scores[r][t, k] for s, r in PAIRS),
            ]
        )
        if ("A", t, k) in arrays:
            for s, r in PAIRS:
                ci.append(
                    [
                        t,
                        k,
                        s,
                        r,
                        scores[s][t, k],
                        scores[r][t, k],
                        *interval(arrays, s, r, t, k),
                        N,
                    ]
                )
    csvfile("comparison.csv", table)
    csvfile("paired_intervals.csv", ci)


def write_manifest(data):
    outputs = [
        "REPORT.md",
        "REPORT.html",
        "comparison.csv",
        "paired_intervals.csv",
        "validation_audit.json",
    ]
    outputs += [
        f"{s}_{t}.json" for s in LABELS for t in (*TASKS, "bleurt", "caption_metrics")
    ]
    files = [
        "eval_adapted.py",
        "eval_adapted_stats.py",
        "eval_adapted_full.py",
        "eval_adapted_report.py",
        "eval_baseline.py",
        "eval_tasks.py",
        "eval_video.py",
        "eval_metrics.py",
        "eval_report.py",
        "train_data.py",
        "train_model.py",
        "qlora_layers.py",
        "qwen_runtime.py",
        "train_vocab.py",
        "vision_features.py",
        "translation_checks.py",
    ]
    archive = {
        "created": datetime.now().astimezone().isoformat(),
        "revision": er.REV,
        "controls_sha256": sha(BASE / "baseline_manifest.json"),
        "seed": 42,
        "draws": N,
        "tokenizer": {
            name: sha(VOCAB_DIR / name)
            for name in (
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
            )
        },
        "vocab_sha256": sha(MAP_PATH),
        "manifests": {
            name: sha(er.SELECTION / name)
            for name in ("words_val.jsonl", "sentences_val.jsonl", "classifier.json")
        },
        "weights": {s: data[s, "asl"]["weights"] for s in LABELS},
        "panels": {t: data["A", t]["spec"] for t in TASKS},
        "scripts": {name: sha(ROOT / name) for name in files},
        "sha256": {name: sha(OUT / name) for name in outputs},
    }
    store("manifest.json", json.dumps(archive, indent=2, allow_nan=False) + "\n")
    for name, h in read(OUT / "manifest.json")["sha256"].items():
        check(sha(OUT / name) == h, name)
    print(
        "Verified",
        len(outputs),
        "files and",
        len(baseline()["sha256"]),
        "baseline files.",
    )


def table(headers, rows, first=1):
    return "\n".join(
        "| " + " | ".join(map(str, row)) + " |"
        for row in [headers, ["---"] * first + ["---:"] * (len(headers) - first), *rows]
    )


def render(data, scores, full, arrays, sentences, findings):
    rows = []
    add = rows.append

    def detail(title, metrics):
        add("### " + title)
        add(
            table(
                ["Metric", *STAGES],
                [
                    [name, *(f"{scores[s][t, k]:,.{digits}f}" for s in STAGES)]
                    for t, k, name, digits in metrics
                ],
            )
        )

    def metric_row(t, k, label, n, d):
        return [label, f"{n:,}", *(f"{scores[s][t, k]:.{d}f}" for s in STAGES)]

    def diff_str(vals, digits):
        v, lo, hi = vals
        return f"{v:+.{digits}f} [{lo:+.{digits}f}, {hi:+.{digits}f}]"

    add("# Sign2Speech V2 · Before merging")
    add("25 December 2026 · Qwen3.5-9B-Base · LoRA epoch 15 and QLoRA96 epoch 7")
    add(
        "**1,774 new evaluations** across eight fixed panels. The four earlier controls supply another 3,548 matched observations. Six panels test general skills independently of ASL training. The two ASL panels reuse validation data. The reserved ASL test set stays sealed."
    )
    add("## What changed")
    add(findings.strip())
    add("## Matched results")
    add(
        "**A** is original BF16 Qwen. **B** packs its feed-forward layers in NF4. **C** adds vocabulary pruning. **D** enables the initially untrained ASL modules on C. Use D to measure the effect of training. **L15** is the trained LoRA base. **Q7** adds the 96 feed-forward adapters to L15."
    )
    add("### External language and video")
    add(table(["Primary metric", "N", *STAGES], [metric_row(*row) for row in MAIN[:6]]))
    add(
        "Higher is better except for bits per byte. N counts questions, WikiText documents, VideoHallucer pairs or VATEX clips. Percentages use the full denominator. These frozen subsets support comparisons within this project."
    )
    add("### Matched ASL validation")
    add(table(["Primary metric", "N", *STAGES], [metric_row(*row) for row in MAIN[6:]]))
    add(
        "The 32-sentence check contains 16 clips per domain. Each adapter reproduced all 32 of its committed translations exactly. Neither the original nor the compact control has a matched full-validation score."
    )
    add("## Paired changes")
    add(
        "Entries show the signed difference and paired 95% interval. Accuracy changes use percentage points. A lower WikiText value is better. An interval crossing zero leaves the direction uncertain."
    )
    for s in LABELS:
        add("### " + ("LoRA 15" if s == "L15" else "QLoRA 7") + " minus each reference")
        refs = ("A", "C", "D") if s == "L15" else ("A", "C", "D", "L15")
        add(
            table(
                ["Metric", *refs],
                [
                    [name, *(diff_str(interval(arrays, s, r, t, k), d) for r in refs)]
                    for t, k, name, n, d in MAIN
                ],
            )
        )
    add("### What changed on the same questions")
    changed = []

    def correctness(stage, task):
        vals = data[stage, task]["results"]
        if task in ("arc", "hellaswag"):
            return {k: r["norm"] == r["gold"] for k, r in vals.items()}
        if task == "videohallucer":
            paired = defaultdict(list)
            for k, r in vals.items():
                paired[k.rsplit("_", 1)[0]].append(r["correct"])
            return {k: all(v) for k, v in paired.items()}
        return {k: r["correct"] for k, r in vals.items()}

    for t, k, name, n, _ in MAIN:
        if not k.endswith("_pct"):
            continue
        lo, q = (correctness(s, t) for s in LABELS)
        counts = [
            sum(lo[key] == left and q[key] == right for key in lo)
            for left, right in (
                (True, True),
                (False, True),
                (True, False),
                (False, False),
            )
        ]
        check(sum(counts) == n, "Transition counts")
        changed.append([name.split(" · ")[0], *counts])
    add(table(["Task", "Both right", "Q7 only", "L15 only", "Both wrong"], changed))
    add(
        "Both video answers must be correct to win a VideoHallucer pair. The two language tasks use normalized choices."
    )
    add("## Full ASL validation")
    add(
        "The following scores use the 1,962 stored translations from each validated checkpoint, covering 1,739 How2Sign and 223 OpenASL sentences. Corpus scores and BLEURT means were recomputed from saved outputs and per-item scores. Both domains have equal weight. These sentences were used to select checkpoints."
    )
    fullvals = []
    for key, label, d in [
        ("chrf", "Mean chrF", 3),
        ("bleu", "Mean BLEU-4", 3),
        ("bleurt", "Mean BLEURT-20", 4),
        ("how2sign_chrf", "How2Sign chrF", 3),
        ("openasl_chrf", "OpenASL chrF", 3),
        ("how2sign_bleurt", "How2Sign BLEURT-20", 4),
        ("openasl_bleurt", "OpenASL BLEURT-20", 4),
        ("repeated_pct", "Repeated phrases % ↓", 2),
        ("capped_pct", "128-token limit % ↓", 2),
    ]:
        v = full["results"][key]
        fullvals.append(
            [
                label,
                f"{v['L15']:.{d}f}",
                f"{v['Q7']:.{d}f}",
                diff_str([v["delta"], *v["ci95"]], d),
            ]
        )
    add(table(["Metric", "L15", "Q7", "Q7 − L15 [95% interval]"], fullvals))
    hist = full["history"]
    add(
        table(
            ["Diagnostic", "L15", "Q7"],
            [
                [
                    "Target loss ↓",
                    *[f"{hist[s]['validation_loss']:.5f}" for s in LABELS],
                ],
                *[
                    [name, *(f"{hist[s]['diagnostics'][k]:,.{dec}f}" for s in LABELS)]
                    for k, name, dec in [
                        ("repeated", "Repeated four-word phrases", 0),
                        ("capped", "Reached 128 tokens", 0),
                        ("distinct", "Distinct translations", 0),
                        ("wins", "Own reference wins out of 1,875", 0),
                        (
                            "mean_sentence_chrf_gap",
                            "Mean chrF margin over a different clip",
                            3,
                        ),
                    ]
                ],
            ],
        )
    )
    add(
        "A translation counts as repetitive if a four-word sequence occurs three or more times. The reference check compares a prediction against its own reference and one for a different clip of similar duration from the same source. Only 1,875 sentences have a suitable comparison. This checks whether details are specific to the clip. It cannot establish that the translation is correct."
    )
    add("### Examples from the fixed ASL panel")
    add(
        "The first validation index in each domain illustrates how much meaning survives. The same clips were used for both models."
    )

    def esc(text):
        import html

        return (
            html.escape(text)
            .replace("|", "&#124;")
            .replace("\n", " ")
            .replace("*", "&#42;")
        )

    for domain, title in (("how2sign", "How2Sign"), ("openasl", "OpenASL")):
        r = min((r for r in sentences if r.source == domain), key=lambda r: r.index)
        add(f"**{title} · clip {r.index}**")
        add(
            table(
                ["Source", "Text"],
                [
                    ["Reference", esc(r.target)],
                    *[
                        [s, esc(data[s, "asl"]["results"][str(r.index)]["text"])]
                        for s in LABELS
                    ],
                ],
                2,
            )
        )
    add("## Supporting scores")
    detail(
        "Language",
        [
            ("arc", "acc_pct", "ARC-Challenge raw %", 2),
            ("hellaswag", "acc_pct", "HellaSwag raw %", 2),
            ("wikitext", "word_perplexity", "WikiText word perplexity ↓", 3),
            ("wikitext", "detokenized_bpb", "Bits per detokenized byte ↓", 5),
            ("wikitext", "tokens", "Tokens", 0),
            ("wikitext", "exact", "Exact round trips out of 60", 0),
        ],
    )
    add(
        "The choice tasks use zero-shot answer likelihood, normalized by answer length for the primary score. WikiText uses separate documents and rolling blocks of 1,024 targets. The original protocol divides by 1,146,785 source bytes. The additional check uses the 1,103,504 UTF-8 bytes actually presented after detokenization."
    )
    detail(
        "Video captions and temporal reasoning",
        [
            ("vatex", "METEOR", "VATEX METEOR", 4),
            ("vatex", "ROUGE-L", "VATEX ROUGE-L", 4),
            ("vatex", "BLEU-4", "VATEX BLEU-4", 4),
            *(
                (
                    "tempcompass",
                    k + "_pct",
                    "TempCompass " + k.replace("_", " ") + " %",
                    2,
                )
                for k in ("action", "attribute_change", "direction", "order", "speed")
            ),
            ("videohallucer", "accuracy_pct", "VideoHallucer individual %", 2),
            *(
                (
                    "videohallucer",
                    k + "_paired_pct",
                    "Paired " + k.replace("_", " ") + " %",
                    2,
                )
                for k in (
                    "object_relation",
                    "temporal",
                    "semantic_detail",
                    "external_factual",
                    "external_nonfactual",
                )
            ),
        ],
    )
    add(
        "TempCompass has 16 questions per dimension. VideoHallucer requires both answers in each pair to be correct, with eight pairs per category. VATEX uses ten references per clip, PTB tokenization and pycocoevalcap 1.2 in its native units. Video inputs use 32 sampled frames without audio, supplied captions or remote judging."
    )
    detail(
        "Translation and isolated signs",
        [
            ("asl", "bleu", "Mean BLEU-4", 3),
            ("asl", "bleurt", "Mean BLEURT-20", 4),
            ("asl", "val_loss", "Target loss ↓", 4),
            ("asl", "how2sign_chrf", "How2Sign chrF", 3),
            ("asl", "openasl_chrf", "OpenASL chrF", 3),
            ("words", "correct", "Signs correct out of 48", 0),
            ("words", "macro_accuracy_pct", "Mean accuracy over 44 labels %", 2),
            ("words", "unmapped", "Unmapped outputs", 0),
            ("words", "ms-asl_pct", "MS-ASL %", 2),
            ("words", "wlasl_pct", "WLASL %", 2),
            ("words", "asl-citizen_pct", "ASL Citizen %", 2),
        ],
    )
    add(
        "Each sign dataset contributes 16 clips. Exact matches ignore case and outer whitespace. Unmapped means the generated text matched none of the 3,691 canonical display labels. Each clip uses free generation without a candidate list."
    )
    detail(
        "Answer checks",
        [
            ("asl", "capped", "ASL limit hits", 0),
            ("asl", "empty", "ASL empty", 0),
            ("asl", "repeated", "ASL repetitive", 0),
            ("words", "empty", "Isolated sign empty", 0),
            ("tempcompass", "invalid", "TempCompass unparsed", 0),
            ("tempcompass", "capped", "TempCompass limit hits", 0),
            ("videohallucer", "invalid", "VideoHallucer unparsed", 0),
            ("videohallucer", "capped", "VideoHallucer limit hits", 0),
            ("vatex", "empty", "VATEX empty", 0),
            ("vatex", "capped", "VATEX limit hits", 0),
        ],
    )
    add(
        "All frozen items have predictions. Unparsed answers count as incorrect. Limit hits include answers with a valid first choice. The original isolated sign panel records text only, so limit hits are unavailable for that task."
    )
    detail(
        "Cached generation on this workstation",
        [
            ("asl", "generation_s", "Seconds for 32 sentences", 2),
            ("asl", "tokens", "Generated tokens", 0),
            ("asl", "tokens_per_s", "Tokens per second", 2),
            ("asl", "p50_s", "Median seconds", 2),
            ("asl", "p95_s", "95th percentile seconds", 2),
            ("runtime", "peak_reserved_gib", "Peak PyTorch reservation in GiB", 2),
        ],
    )
    add(
        "Batch one includes feature reads, prompt assembly and greedy generation with MTP off. Sentence generation stops at 128 tokens, signs at 16, video questions at 8 and captions at 48. The timing excludes model load, raw video encoding and target loss. Output length varies. Peak reservation covers the whole benchmark process. Deployment latency and memory still require measurements on an exported model."
    )
    add("## Reproducibility")
    add(
        "- Both adapters ran unmerged. The LoRA checkpoint contributed 44 learned tensors. QLoRA retained those tensors and added 192 across the 96 feed-forward projections. Every loaded tensor matched its checkpoint. No training, merging or export ran.\n"
        "- A uses 248,320 rows and CPU lookup and projection. B retains that vocabulary with CUDA lookup and projection. C, D and both trained models use 147,456 rows. Each vocabulary omits 243 reserved rows from scoring. B minus A includes both placement and arithmetic differences.\n"
        "- All 42 baseline files were checked against their stored hashes. The panel specifications, IDs, classification map, cached ASL identifiers and hashes of the sampled visual features matched the original controls. Reference text was used for scoring only.\n"
        "- Intervals use 2,000 paired percentile draws starting at seed 42. The same questions, documents or source videos are drawn for both models, keeping paired questions and repeated sources together. ASL resampling stays within each dataset. The full validation covers 115 How2Sign and 138 OpenASL sources. Corpus chrF, BLEU and CIDEr are recomputed on every draw, including CIDEr document frequencies. BLEURT-20 uses the local CPU scorer.\n"
        "- SacreBLEU 2.6.0 uses default chrF and case-sensitive 13a BLEU with exponential smoothing. Intervals describe sampling variability within these panels, without adjustment for multiple comparisons or checkpoint selection. They do not measure training-seed variation. No model was selected using reserved test data."
    )
    add("Qwen3.5-9B-Base revision `" + er.REV + "`")
    add(
        "[Comparison CSV](comparison.csv) · [Paired intervals](paired_intervals.csv) · [Full validation](validation_audit.json) · [Verification manifest](manifest.json) · [Original benchmarks](../BASELINES.md) · [Protocol](../../../V2_EVALUATION.md)"
    )
    return "\n\n".join(rows) + "\n"


def figure(arrays):
    metrics = [
        (t, k, label.split(" · ")[0])
        for t, k, label, _, _ in MAIN
        if k.endswith("_pct")
    ]
    vals = [[interval(arrays, s, "D", t, k) for s in LABELS] for t, k, _ in metrics]
    limit = max(
        5, math.ceil(max(abs(v) for pair in vals for row in pair for v in row) / 5) * 5
    )

    def x(v):
        return 482 + 274 * v / limit

    parts = [
        "<figure><figcaption>Accuracy change from step zero</figcaption>",
        "<p>Percentage points and paired 95% intervals. Each row uses the same scale. Higher is better.</p>",
        '<svg role="img" aria-label="Paired accuracy differences from D" viewBox="0 0 940 360" xmlns="http://www.w3.org/2000/svg">',
        '<g fill="#526274" font-size="14">',
    ]
    for v in (-limit, -limit / 2, 0, limit / 2, limit):
        c = "#6a8296" if v == 0 else "#dfE7ea"
        parts.append(
            f'<path d="M{x(v)} 40 V346" stroke="{c}" stroke-width="1.3"/><text x="{x(v)}" y="25" text-anchor="middle">{v:+g}</text>'
        )
    parts.append("</g>")
    colors = ("#09685d", "#5443b3")
    for i, (_, _, title) in enumerate(metrics):
        y = 68 + i * 61
        parts.append(
            f'<text x="2" y="{y + 5}" font-size="16" font-weight="600" fill="#1d3446">{title}</text>'
        )
        for j, (v, lo, hi) in enumerate(vals[i]):
            ypos = y + 10 * (2 * j - 1)
            c = colors[j]
            shape = (
                f'<circle cx="{x(v)}" cy="{ypos}" r="5" fill="{c}"/>'
                if j == 0
                else f'<rect x="{x(v) - 4.5}" y="{ypos - 4.5}" width="9" height="9" fill="{c}"/>'
            )
            parts.append(
                f'<path d="M{x(lo)} {ypos} H{x(hi)} M{x(lo)} {ypos - 4} v8 M{x(hi)} {ypos - 4} v8" stroke="{c}" stroke-width="2"/>{shape}'
            )
            parts.append(
                f'<text x="797" y="{ypos + 5}" font-size="14" fill="{c}">{LABELS[j]}</text>'
                f'<text x="917" y="{ypos + 5}" font-size="15" font-weight="600" text-anchor="end" fill="{c}">{v:+.2f}</text>'
            )
    return "".join(parts) + "</svg></figure>"


def webpage(md, arrays):
    css = """
    :root{font:16px/1.58 'Segoe UI',sans-serif;color:#21374b;background:#eef2f4}
    *{box-sizing:border-box}
    body{margin:0 auto 4rem;max-width:1210px}
    main{background:#fff;padding:4% 6% 5%;border-top:7px solid #147563}
    h1,h2,h3,figcaption{line-height:1.18;letter-spacing:-.025em;color:#142c40}
    h1{margin:.2em 0;font-size:clamp(2rem,4.5vw,3.35rem)}
    h1+p{font-size:1.03em;color:#5a6877;margin:1em 0 2em}
    h1+p+p{background:#edf6f4;border-left:4px solid #147563;padding:1.15em 1.3em;color:#113f37}
    h2{font-size:1.85rem;margin:2em 0 .6em;padding-top:1em;border-top:1px solid #d5e1e6}
    h2:first-of-type{border:0;margin-top:1em;padding:0}
    h3,figcaption{font-size:1.19rem;font-weight:650;margin:1.55em 0 .65em}
    a{color:#09685d;text-underline-offset:.22em}
    a:hover{color:#5443b3}
    li{margin:.6em 0}
    figure{margin:2em 0 0;padding:1.2em 1.5em;border:1px solid #d5e1e6;border-radius:8px;overflow:auto}
    figcaption{margin:0}figure p{font-size:14px;margin:.3em 0 1em;color:#526274}
    svg{width:100%;min-width:630px;font-variant-numeric:tabular-nums}
    section{overflow-x:auto;margin:1em 0}
    table{border-collapse:collapse;width:100%;font-size:.9rem;font-variant-numeric:tabular-nums;line-height:1.35}
    td,th{text-align:left;padding:.65rem .67rem;border-bottom:1px solid #e0e7eb;vertical-align:top}
    th{background:#1c3549;color:#fff;font-weight:600;white-space:nowrap}
    tr:nth-child(even){background:#f6f8fa}
    td:first-child{font-weight:600;min-width:100px}
    td[style*="right"]{white-space:nowrap}
    table.models td:nth-last-child(2){color:#085d52;font-weight:600;background:#edf7f3}
    table.models td:last-child{color:#49399f;font-weight:600;background:#f3f1fb}
    table.models th:nth-last-child(2){background:#09685d}
    table.models th:last-child{background:#5443b3}
    code{overflow-wrap:anywhere}
    @media print{body{margin:0}main{padding:0}:root{font-size:10pt;background:#fff}
      figure,table,tr{break-inside:avoid}h2,h3{break-after:avoid}
      section{overflow:visible}td,th{padding:4px;font-size:8pt}th{color:#111;background:#eee}
      svg{min-width:0}td[style*="right"]{white-space:normal}}
    """
    body = markdown.markdown(md, extensions=["tables"])

    def fmt(m):
        content = m.group()
        if (
            "L15</th>" in content
            and "Q7</th>" in content
            and "Q7 − L15" not in content
            and "D</th>" in content
        ):
            content = content.replace("<table>", '<table class="models">')
        return "<section>" + content + "</section>"

    body = re.sub(r"<table>.*?</table>", fmt, body, flags=re.DOTALL)
    pos = body.index("<h2>Paired changes")
    body = body[:pos] + figure(arrays) + body[pos:]
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Sign2Speech V2 · LoRA and QLoRA benchmark comparison</title>"
        "<style>"
        + css
        + "</style></head><body><main>"
        + body
        + "</main></body></html>\n"
    )


def build(folder, findings=None):
    data, full, sentences, words = validate(folder)
    scores = collect(data, words)
    arrays = samples(data, STAGES, scores, sentences, words)
    write_scores(scores, arrays)
    for t, k, name, _, d in MAIN:
        print(name, [round(scores[s][t, k], d) for s in STAGES], flush=True)
        for s, r in (("L15", "D"), ("Q7", "D"), ("Q7", "L15")):
            print(s, r, *(round(v, d) for v in interval(arrays, s, r, t, k)))
    if findings:
        md = render(data, scores, full, arrays, sentences, findings)
        page = webpage(md, arrays)
        check(
            page.count("<table") >= 12
            and page.count("</table>") == page.count("<table"),
            "HTML tables",
        )
        store("REPORT.md", md)
        store("REPORT.html", page)
        write_manifest(data)


FINDINGS = "**QLoRA 7 reduced repetition. Its translation accuracy is close to LoRA 15.** Across 1,962 ASL validation sentences, QLoRA reduced repetitive translations from 262 to 188 and length-limit hits from 124 to 69. The 0.038-point gain in mean chrF falls within sampling uncertainty. LoRA scored slightly higher on BLEU and BLEURT. The checkpoints split the domain results.\n\n**Both adapters improved ASL scores over the controls.** On the matched 32 clips, chrF climbed from 10.89 for original Qwen and 9.09 for step zero to 19.11 for LoRA and 18.89 for QLoRA. Both models got the same seven isolated signs correct, all on MS-ASL. They missed all 32 clips from ASL Citizen and WLASL. The examples below show fluent sentences that invent the subject of the clip.\n\n**General captioning suffered.** VATEX CIDEr dropped from 0.7072 for original Qwen and 0.7491 for step zero to 0.4663 for LoRA and 0.4166 for QLoRA. Captions also shortened from 17.2 tokens at step zero to 11.3 and 10.7 tokens on average. On one clip of hands tying a fishing hook, original Qwen and step zero identified fishing line, LoRA described paper and string, and QLoRA produced a spelling exercise. This is one example of confusing hand activity with signing. The clip ID is `sldlahvl3Tc_000008_000018`.\n\n**Language and temporal results were mixed.** Both models trailed original Qwen on ARC, HellaSwag, temporal questions and paired hallucination checks. QLoRA answered a net three more ARC questions than LoRA, one fewer HellaSwag question and the same number of temporal questions and hallucination pairs. LoRA assigned higher likelihood to 55 of the 60 WikiText documents than QLoRA.\n\n**Keep both checkpoints unmerged for now.** QLoRA 7 has the stronger repetition result. LoRA 15 retained more general captioning ability. Neither has demonstrated reliable general ASL transcription. A blinded review of actions, named objects and negation would help resolve the trade-off before export."

if __name__ == "__main__":
    build(Path(sys.argv[1]), FINDINGS)
