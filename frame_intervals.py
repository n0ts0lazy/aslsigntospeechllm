"""Recompute stratified paired uncertainty from the finished validation report, CPU only."""
import json
import math

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

from epochs import digest
from frame_checkpoint import OUT
from frame_panel import BANDS, DOMAINS
from validation_cache import write_json


def intervals(items, review, base, draws=10000):
    rng = np.random.default_rng(42)
    result = {}
    overall = {}
    for domain in DOMAINS:
        group = [p for p in items if p["domain"] == domain]
        rows = [review[p["index"]] for p in group]
        weights = np.zeros((draws, len(rows)), dtype=np.int64)
        for lo, _ in BANDS:
            columns = [i for i, p in enumerate(group) if p["band"] == lo]
            size = len(columns)
            weights[:, columns] = rng.multinomial(size, np.full(size, 1 / size), draws)
        result[domain] = {}
        for name, scorer in (("chrf", CHRF()), ("bleu", BLEU())):
            gap = np.zeros(draws)
            for arm, sign in (("32", -1), ("64", 1)):
                hyp = [r["predictions"][arm] for r in rows]
                refs = [[r["reference"] for r in rows]]
                stats = np.asarray(scorer._extract_corpus_statistics(hyp, refs))

                def score(values):
                    return scorer._compute_score_from_stats(values.tolist()).score

                if not math.isclose(score(stats.sum(0)), base[domain][arm][name], abs_tol=1e-9):
                    raise ValueError("Score disagrees with paired report")
                gap += sign * np.asarray([score(v) for v in weights @ stats])
            overall[name] = overall.get(name, 0) + gap / len(DOMAINS)
            result[domain][name] = np.quantile(gap, [.025, .975]).tolist()
    result["all"] = {name: np.quantile(values, [.025, .975]).tolist()
                     for name, values in overall.items()}
    return result


def main():
    report = json.loads((OUT / "results.json").read_bytes())
    panel = json.loads((OUT / "panel.json").read_bytes())
    rows = {r["index"]: r for r in json.loads((OUT / "review.json").read_bytes())}
    if digest(OUT / "panel.json") != report["panel"] or len(rows) != report["count"]:
        raise ValueError("Report does not match the panel")
    ci = intervals(panel["items"], rows, report["groups"])
    ci["all"]["bleurt"] = report["bleurt_delta_ci95"]
    lines = ["## Paired changes", "", "64 frames minus 32 frames. Each 95% interval uses 10,000 "
             "paired resamples within each dataset and frame-count band. Each source appears once "
             "in the panel. Corpus scores are recomputed for every draw.", "",
             "| Group | Metric | Change | 95% interval |", "|---|---|---:|---:|"]
    for group in ("all", *DOMAINS):
        scores = report["groups"][group]
        for metric, (lo, hi) in ci[group].items():
            delta = scores["64"][metric] - scores["32"][metric]
            lines.append(f"| {group} | {metric} | {delta:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    write_json(OUT / "intervals.json", dict(sha256=report["sha256"], panel=report["panel"], ci=ci))
    path = OUT / "REPORT.md"
    original = path.read_text(encoding="utf8").split("## Paired changes")[0]
    if report["sha256"] not in original:
        raise ValueError("Report checkpoint mismatch")
    path.write_text(original.rstrip() + "\n\n" + "\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
