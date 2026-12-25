"""Reconcile the local A–D predictions and write the pre-training comparison on CPU."""

import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

from download_qwen import REV
from eval_prepare import PANELS, rank
from storage_paths import SELECTION
from train_data import Row, classifier, select, target_for

OUT = Path(__file__).resolve().parent / "runs/evaluation"
STAGES = "ABCD"
SIZES = dict(
    asl=32,
    words=48,
    arc=299,
    hellaswag=256,
    wikitext=60,
    tempcompass=80,
    vatex=32,
    videohallucer=80,
)
DOMAINS = ("how2sign", "openasl")


def digest(value, ascii_only=False):
    data = json.dumps(value, sort_keys=True, ensure_ascii=ascii_only, allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def require(ok, name):
    if not ok:
        raise ValueError(f"Baseline verification failed for {name}")


def verify_inputs(data, rows):
    """Check the manifest IDs, references, label map and benchmark prompts independently."""
    mapping = classifier()
    groups = defaultdict(list)
    for i, line in enumerate((SELECTION / "words_val.jsonl").read_bytes().splitlines()):
        r = json.loads(line)
        groups[r["dataset"]].append(Row("words", "val", i, r, target_for("words", r, mapping)))
    words = [r for k in sorted(groups) for r in sorted(groups[k], key=lambda r: rank(r.index))[:16]]
    for task, items in (("asl", rows), ("words", words)):
        doc = data["A", task]
        key = digest([(r.index, r.record["sha256"], r.target) for r in items])
        require(key == doc["spec"]["inputs"], task)
        require({str(r.index) for r in items} == doc["results"].keys(), task)
    for s in STAGES:
        require(data[s, "words"]["spec"]["classifier"] == mapping["mapping_sha256"], "label map")
        for r in words:
            pred = data[s, "words"]["results"][str(r.index)]
            require(
                pred["category"] == r.source
                and pred["correct"]
                == (pred["text"].strip().casefold() == r.target.strip().casefold()),
                "word match",
            )
        for r in rows:
            require(data[s, "asl"]["results"][str(r.index)]["domain"] == r.source, "ASL source")
    for task in SIZES.keys() - {"asl", "words"}:
        doc = data["A", task]
        panel = json.loads((PANELS / f"{task}.json").read_bytes())
        require(digest(panel) == doc["spec"]["inputs"], task)
        require({r["id"] for r in panel} == doc["results"].keys(), task)


def load_results():
    data, hashes = {}, {}
    for s in STAGES:
        for task in (*SIZES, "bleurt", "caption_metrics"):
            name = f"{s}_{task}.json"
            raw = (OUT / name).read_bytes()
            hashes[name] = hashlib.sha256(raw).hexdigest()
            data[s, task] = doc = json.loads(raw)
            require(bool(doc.get("scores")), name)
            digest(doc)  # Reject nonfinite values, including item-level loss.
            if task not in SIZES:
                origin = "asl" if task == "bleurt" else "vatex"
                preds = data[s, origin]["results"]
                require(doc["digest"] == digest(preds, True), name)
                if task == "bleurt":
                    require(doc["scores"]["items"].keys() == preds.keys(), name)
                continue
            require(
                (doc["stage"], doc["task"], doc["revision"], doc["seed"]) == (s, task, REV, 42),
                name,
            )
            require(len(doc["results"]) == doc["spec"]["count"] == SIZES[task], name)
            require(doc["spec"] == data["A", task]["spec"], name)
            require(doc["results"].keys() == data["A", task]["results"].keys(), name)
    for task in ("wikitext", "arc", "hellaswag"):
        for k, r in data["C", task]["results"].items():
            d = data["D", task]["results"][k]
            require(all(d[m] == r[m] for m in r if m != "seconds"), "text-only C/D parity")
    return data, hashes


def asl_intervals(data, rows):
    """Paired bootstrap with whole videos sampled within each domain."""
    rng = np.random.default_rng(42)
    samples = np.zeros((2000, 4, 3))
    for domain in DOMAINS:
        items = [r for r in rows if r.source == domain]
        sources = [r.record["source"] for r in items]
        groups = np.unique(sources)
        weights = rng.multinomial(len(groups), np.ones(len(groups)) / len(groups), len(samples))
        weights = weights[:, np.searchsorted(groups, sources)]
        for i, s in enumerate(STAGES):
            pred = data[s, "asl"]["results"]
            hyps = [pred[str(r.index)]["text"] for r in items]
            refs = [[r.target for r in items]]
            scores = data[s, "asl"]["scores"]["domains"][domain]
            for j, (metric, key) in enumerate(((CHRF(), "chrf"), (BLEU(), "bleu"))):
                stats = np.asarray(metric._extract_corpus_statistics(hyps, refs))

                def score(row, metric=metric):
                    return metric._compute_score_from_stats(row.tolist()).score

                require(math.isclose(score(stats.sum(0)), scores[key]), f"{domain} {key}")
                draws = [score(row) for row in weights @ stats]
                samples[:, i, j] += np.asarray(draws) / 2
            semantic = data[s, "bleurt"]["scores"]
            v = [semantic["items"][str(r.index)] for r in items]
            require(math.isclose(mean(v), semantic[domain]), domain)
            samples[:, i, 2] += (weights @ v) / weights.sum(1) / 2
    return samples


def collect(data, stage):
    scores = {k: v["scores"] for (s, k), v in data.items() if s == stage}

    def items(task):
        return list(data[stage, task]["results"].values())

    asl = scores["asl"]
    metrics = {}
    for key in ("chrf", "bleu", "val_loss", "capped", "tokens", "generation_s"):
        metrics["asl", key] = asl[key]
    metrics["asl", "bleurt"] = scores["bleurt"]["mean"]
    metrics["asl", "empty"] = sum(d["empty"] for d in asl["domains"].values())
    for domain in DOMAINS:
        for key in ("chrf", "bleu"):
            metrics["asl", domain + "_" + key] = asl["domains"][domain][key]
        metrics["asl", domain + "_bleurt"] = scores["bleurt"][domain]
    timing = [r["generate_s"] for r in items("asl")]
    metrics["asl", "tokens_per_s"] = asl["tokens"] / sum(timing)
    for p in (50, 95):
        metrics["asl", f"p{p}_s"] = float(np.percentile(timing, p))
    metrics["runtime", "peak_reserved_gib"] = max(
        data[stage, t]["hardware"]["peak_vram_gib"] for t in SIZES
    )
    for task in ("arc", "hellaswag"):
        for key, answer in (("acc", "pred"), ("acc_norm", "norm")):
            acc = mean(r[answer] == r["gold"] for r in items(task))
            require(acc == scores[task][key], task)
            metrics[task, key + "_pct"] = 100 * acc
    for key in ("bits_per_byte", "word_perplexity", "tokens", "exact"):
        metrics["wikitext", key] = scores["wikitext"][key]
    for task in ("words", "tempcompass", "videohallucer"):
        acc = mean(r["correct"] for r in items(task))
        require(acc == scores[task]["accuracy"], task)
        metrics[task, "accuracy_pct"] = 100 * acc
        for category, v in scores[task]["groups"].items():
            metrics[task, category + "_pct"] = 100 * v
    metrics["videohallucer", "paired_pct"] = 100 * scores["videohallucer"]["both_correct"]
    for task in ("tempcompass", "videohallucer", "vatex"):
        for key in ("empty", "capped", "invalid"):
            if key in scores[task]:
                metrics[task, key] = scores[task][key]
    for key, v in scores["caption_metrics"].items():
        metrics["vatex", "ROUGE-L" if key == "Rouge" else key] = v
    return metrics


def comparison(data, scores, samples):
    lines = [
        "# Sign2Speech V2 · Before fine-tuning",
        "",
        f"**{sum(SIZES.values()) * 4:,} evaluations verified** · 887 items per configuration · 8 tasks · seed 42",
        "",
        "**Use D as the starting point for the pilot.** Compare the first validated checkpoint with D on the same 32 sentences. Keep A as the reference for the original weights. These are small development panels. The project's ASL test data remains sealed.",
        "",
        "| Configuration | Language weights | Vocabulary rows | ASL processing |",
        "|---|---|---:|---|",
        "| A · Original | BF16, lookup and output head on CPU | 248,320 | Bypassed |",
        "| B · Packed | NF4 feed-forward, BF16 attention | 248,320 | Bypassed |",
        "| C · Compact | Same as B | 147,456 | Bypassed |",
        "| D · Step zero | Same as C, rank-8 LoRA at initialization | 147,456 | Spatial and temporal adapters enabled |",
        "",
        "All four used the same cached validation features and matched external video features. A measures original weights under V2 input controls. A to B changes both arithmetic and device placement. Each vocabulary excludes 243 reserved rows from scoring.",
    ]

    def table(title, entries):
        lines.extend(
            ["", "## " + title, "", "| Metric | A | B | C | D |", "|---|---:|---:|---:|---:|"]
        )
        for label, task, key, places in entries:
            cells = [f"{scores[s][task, key]:,.{places}f}" for s in STAGES]
            lines.append("| " + " | ".join([label] + cells) + " |")

    table(
        "ASL validation",
        [
            ("Mean corpus chrF ↑", "asl", "chrf", 3),
            ("Mean corpus BLEU-4 ↑", "asl", "bleu", 3),
            ("Mean BLEURT-20 ↑", "asl", "bleurt", 4),
            ("Target loss ↓", "asl", "val_loss", 4),
            ("How2Sign chrF · 16 clips", "asl", "how2sign_chrf", 3),
            ("OpenASL chrF · 16 clips", "asl", "openasl_chrf", 3),
            ("Reached 128 tokens · 32 clips", "asl", "capped", 0),
            ("Empty translations · 32 clips", "asl", "empty", 0),
            ("Isolated sign exact match % · 48 clips", "words", "accuracy_pct", 2),
        ],
    )
    lines.extend(
        [
            "",
            "Each sentence corpus has equal weight. SacreBLEU 2.6.0 uses 13a BLEU and default chrF on the 0–100 scale. BLEURT-20 uses the local PyTorch scorer. Isolated signs use free generation with case and surrounding spaces ignored, 16 per dataset.",
            "",
            "### Paired changes on the same sentences",
            "",
            "| Change | Different outputs | chrF Δ [95% interval] | BLEU Δ [95% interval] | BLEURT Δ [95% interval] |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for a, b in ("AB", "BC", "CD", "AD"):
        left, right = (data[s, "asl"]["results"] for s in (a, b))
        changed = sum(left[k]["text"] != right[k]["text"] for k in left)
        values = samples[:, STAGES.index(b)] - samples[:, STAGES.index(a)]
        cells = [f"{b} − {a}", f"{changed}/32"]
        for j, key in enumerate(("chrf", "bleu", "bleurt")):
            low, high = np.percentile(values[:, j], [2.5, 97.5])
            delta = scores[b]["asl", key] - scores[a]["asl", key]
            cells.append(f"{delta:+.3f} [{low:+.3f}, {high:+.3f}]")
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Intervals use 2,000 paired resamples of source videos within each dataset, keeping clips from the same video together. Both corpus scores are recomputed on each draw. An interval spanning zero leaves the direction uncertain.",
        ]
    )
    table(
        "General language and video",
        [
            ("ARC-Challenge normalized % · 299", "arc", "acc_norm_pct", 2),
            ("ARC-Challenge raw %", "arc", "acc_pct", 2),
            ("HellaSwag normalized % · 256", "hellaswag", "acc_norm_pct", 2),
            ("HellaSwag raw %", "hellaswag", "acc_pct", 2),
            ("WikiText-2 bits per byte ↓ · 60 documents", "wikitext", "bits_per_byte", 5),
            ("WikiText-2 word perplexity ↓", "wikitext", "word_perplexity", 3),
            ("WikiText-2 tokens", "wikitext", "tokens", 0),
            ("Exact round trips · 60 documents", "wikitext", "exact", 0),
            ("TempCompass correct % · 80", "tempcompass", "accuracy_pct", 2),
            ("TempCompass unparsed answers", "tempcompass", "invalid", 0),
            ("VideoHallucer both correct % · 40 pairs", "videohallucer", "paired_pct", 2),
            ("VideoHallucer individual % · 80", "videohallucer", "accuracy_pct", 2),
            ("VATEX CIDEr · 32 clips", "vatex", "CIDEr", 4),
            ("VATEX METEOR", "vatex", "METEOR", 4),
            ("VATEX ROUGE-L", "vatex", "ROUGE-L", 4),
            ("VATEX BLEU-4", "vatex", "BLEU-4", 4),
        ],
    )
    lines.extend(
        [
            "",
            "Text-only item likelihoods matched exactly between C and D. Zero-shot choice scores use raw and character-normalized likelihoods. WikiText uses rolling blocks of up to 1,024 targets with one preceding token. No document joins.",
            "",
            "External videos use 32 sampled frames, no supplied audio or subtitle tracks and strict local answer parsing. Invalid answers count as wrong. VATEX uses re-encoded validation clips with ten English references each and raw pycocoevalcap scores. These local subsets and protocols limit comparisons with public leaderboards.",
        ]
    )
    table(
        "Runtime on this workstation",
        [
            ("ASL generation time · 32 clips, s", "asl", "generation_s", 2),
            ("ASL output tokens", "asl", "tokens", 0),
            ("ASL output tokens/s", "asl", "tokens_per_s", 2),
            ("ASL median completion, s", "asl", "p50_s", 2),
            ("ASL p95 completion, s", "asl", "p95_s", 2),
            ("Peak PyTorch GPU reservation, GiB", "runtime", "peak_reserved_gib", 2),
        ],
    )
    lines.extend(
        [
            "",
            "ASL timings include the cached feature read, prompt and greedy generation at batch one with MTP off. They exclude model loading, raw video encoding and teacher-forced loss. Output lengths vary. Peak reservation is the largest process high-water mark reported at a task boundary. Other applications and driver overhead are excluded.",
            "",
            f"Qwen3.5-9B-Base revision {REV}. [Metric breakdown](baseline_metrics.csv) · [Input and result hashes](baseline_manifest.json) · [Evaluation protocol](../../V2_EVALUATION.md)",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    data, hashes = load_results()
    rows = select("val", 42)
    verify_inputs(data, rows)
    samples = asl_intervals(data, rows)
    scores = {s: collect(data, s) for s in STAGES}
    text = comparison(data, scores, samples)
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["task", "metric", *STAGES, "B_minus_A", "C_minus_B", "D_minus_C", "D_minus_A"])
    for key in scores["A"]:
        values = [scores[s][key] for s in STAGES]
        a, b, c, d = values
        writer.writerow([*key, *values, b - a, c - b, d - c, d - a])
    output = {"BASELINES.md": text, "baseline_metrics.csv": buf.getvalue()}
    for name, body in output.items():
        hashes[name] = hashlib.sha256(body.encode()).hexdigest()
    manifest = dict(
        revision=REV, seed=42, tasks={t: data["A", t]["spec"] for t in SIZES}, sha256=hashes
    )
    output["baseline_manifest.json"] = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    for name, body in output.items():
        path = OUT / name
        temp = path.with_suffix(path.suffix + ".tmp")
        temp.write_bytes(body.encode())
        temp.replace(path)
    print(
        f"Verified {len(data)} input files and saved {len(scores['A'])} metrics per stage to {OUT}"
    )


if __name__ == "__main__":
    main()
