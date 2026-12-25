"""Paired validation reporting. The fixed panel contains one clip per source."""
import json
from statistics import mean

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

from frame_checkpoint import OUT
from frame_panel import BANDS, DOMAINS, memory_check
from translation_checks import repeated
from validation_cache import write_json


def metrics(items, docs, refs, scores):
    ids = [item["index"] for item in items]
    rows = [docs[i] for i in ids]
    hyp = [r["text"] for r in rows]
    reference = [refs[i] for i in ids]
    return dict(count=len(ids), chrf=CHRF().corpus_score(hyp, [reference]).score,
                bleu=BLEU().corpus_score(hyp, [reference]).score,
                bleurt=mean(scores[i] for i in ids),
                val_loss=sum(r["loss"] * r["targets"] for r in rows) / sum(r["targets"] for r in rows),
                repeated=sum(repeated(h) for h in hyp), capped=sum(r["tokens"] == 128 for r in rows),
                empty=sum(not h.strip() for h in hyp), distinct=len(set(hyp)),
                median_vision_s=float(np.median([r["encode_s"] for r in rows])),
                median_generation_s=float(np.median([r["generate_s"] for r in rows])),
                p95_generation_s=float(np.percentile([r["generate_s"] for r in rows], 95)),
                generation_peak_gib=max(r["generation_peak_gib"] for r in rows))


def paired(items, refs, docs, semantic):
    groups = {"all": items}
    for domain in DOMAINS:
        groups[domain] = [p for p in items if p["domain"] == domain]
    for lo, hi in BANDS:
        groups[f"{lo}-{hi or 'plus'}"] = [p for p in items if p["band"] == lo]
    groups.update({f"{d}-{lo}": [p for p in groups[d] if p["band"] == lo]
                   for d in DOMAINS for lo, _ in BANDS})
    if any(not g for g in groups.values()):
        raise ValueError("Missing comparison stratum")
    values = {name: {arm: metrics(group, rows, refs, semantic[arm]) for arm, rows in docs.items()}
              for name, group in groups.items()}
    for arm in docs:
        for key in ("chrf", "bleu", "bleurt"):
            values["all"][arm][key] = mean(values[d][arm][key] for d in DOMAINS)
    # Resample paired source IDs within each domain and length range.
    rng = np.random.default_rng(42)
    intervals = []
    for d in DOMAINS:
        for lo, _ in BANDS:
            ids = [p["index"] for p in groups[f"{d}-{lo}"]]
            gaps = [semantic["64"][i] - semantic["32"][i] for i in ids]
            intervals.append(rng.choice(gaps, size=(10000, len(gaps))).mean(axis=1))
    delta = np.mean(intervals, axis=0)
    return values, np.quantile(delta, [.025, .975]).tolist()


def report(sha, panel, records, panel_hash):
    from eval_metrics import bleurt_scores
    memory_check(5)
    docs, refs, checks = {"32": {}, "64": {}}, {}, []
    items = panel["items"]
    for p in items:
        i = p["index"]
        data = json.loads((OUT / "pairs" / f"{i}.json").read_bytes())
        if (data["index"] != i or data["sha256"] != sha or data["panel"] != panel_hash
                or data["domain"] != p["domain"] or records[i].get("split", "val") != "val"
                or data["results"]["32"]["targets"] != data["results"]["64"]["targets"]):
            raise ValueError("Unmatched evaluation pair")
        refs[i] = records[i]["text"].strip()
        checks.append(data["cached32_agrees"])
        for arm in docs:
            docs[arm][i] = dict(data["results"][arm], domain=p["domain"])
    scores = bleurt_scores(refs, docs)
    semantic = {arm: row["items"] for arm, row in scores.items()}
    groups, ci = paired(items, refs, docs, semantic)
    result = dict(sha256=sha, panel=panel_hash, count=len(items), groups=groups,
                  cached32_agreements=sum(checks), bleurt_delta_ci95=ci, per_clip_bleurt=semantic)
    write_json(OUT / "results.json", result)
    review = [dict(index=i, domain=docs["32"][i]["domain"], reference=refs[i],
                   predictions={a: docs[a][i]["text"] for a in docs}) for i in refs]
    write_json(OUT / "review.json", review)
    lines = ["# Epoch 8 · 32 versus 64 frames", "",
             f"Paired validation on {len(items)} clips from distinct sources. Both inputs were freshly "
             "encoded at 224 × 224, one clip at a time, from the same decoded timeline. "
             "Each arm used the same greedy decoder and 128-token limit.", "",
             "Overall chrF, BLEU and BLEURT give each dataset equal weight. Length groups use original frame "
             "counts. The sample includes only clips with at least 64 frames. It overrepresents long clips "
             "and does not estimate quality on the entire validation set.", "",
             "| Group | Frames | Clips | chrF | BLEU | BLEURT | Repeated | Capped | Empty | Loss |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for group, arms in groups.items():
        for arm, r in arms.items():
            lines.append(f"| {group} | {arm} | {r['count']} | {r['chrf']:.3f} | {r['bleu']:.3f} | "
                         f"{r['bleurt']:.4f} | {r['repeated']} | {r['capped']} | {r['empty']} | {r['val_loss']:.4f} |")
    overall = groups["all"]
    gap = overall["64"]["bleurt"] - overall["32"]["bleurt"]
    lines.extend(["", f"BLEURT change for 64 minus 32 was {gap:+.4f}. The paired 95% bootstrap "
                  f"interval was [{ci[0]:+.4f}, {ci[1]:+.4f}] over 10,000 stratified draws. "
                  "Review meaning on the same clips before changing training.",
                  "", "## Resource measurements", "",
                  "| Frames | Median vision s | Median generation s | p95 generation s | Peak allocated GiB during generation |",
                  "|---|---:|---:|---:|---:|"])
    for arm, r in overall.items():
        lines.append(f"| {arm} | {r['median_vision_s']:.3f} | {r['median_generation_s']:.3f} | "
                     f"{r['p95_generation_s']:.3f} | {r['generation_peak_gib']:.2f} |")
    lines.extend(["", "Shared media decoding and reference scoring are excluded from the timing columns. "
                  "Vision and decoder ran sequentially. The memory measurement applies to generation only.",
                  "", f"Fresh 32-frame output matched {sum(checks)} of {len(items)} cached validation outputs exactly. "
                  "Vision batch shape can affect this agreement.", "",
                  "A repeated output contains the same four-word sequence three or more times. "
                  "Capped outputs generated 128 tokens. Review [the paired predictions](review.json) "
                  "and [the detailed metrics](results.json).", "",
                  f"Checkpoint SHA-256 `{sha}`", "", f"Panel SHA-256 `{panel_hash}`", ""])
    (OUT / "REPORT.md").write_text("\n".join(lines), encoding="utf8")
    print("\n".join(lines), flush=True)
