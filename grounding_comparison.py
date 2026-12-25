"""Rebuild a local CSV of raw validation deltas, independent of model selection."""
import csv
import json
import os
from pathlib import Path

from epoch_bleurt import ROOT, FULL, OUTPUT, commits


def compare():
    archive = ROOT / "preserved_weight/before_epoch3_restart"
    destination = OUTPUT.parent / "grounding_comparison.csv"
    base = {}
    rows = []
    for group, folder, epochs in (("original", archive/"original", {7}),
                                  ("alignment", archive/"alignment", {9}),
                                  ("grounding", FULL, None)):
        for e, signature, name, sha, data in commits(folder):
            if e < 3 or (epochs and e not in epochs):
                continue
            file = Path(name).with_suffix(".json").name
            if epochs:
                semantic = archive/"reports"/("full_bleurt-"+file)
                checks = archive/"reports"/("translation_checks-"+file)
            else:
                semantic = OUTPUT/file
                checks = OUTPUT.parent/"translation_checks"/file
                if not semantic.exists() or not checks.exists():
                    continue
            score, review = (json.loads(p.read_bytes()) for p in (semantic, checks))
            if any((r["signature"],r["sha256"],r["checkpoint"]) != (signature,sha,name)
                   for r in (score,review)) or score["count"] != 1962 or review["overall"]["count"] != 1962:
                raise ValueError("Checkpoint or coverage mismatch")
            values = json.loads(data)
            counts = review["overall"]
            metrics = dict(chrF=values["chrf"], BLEU=values["bleu"], BLEURT=score["scores"]["mean"],
                           loops=counts["repeated"], capped=counts["capped"],
                           specificity_pct=100*counts["wins"]/counts["paired"])
            row = dict(run=group, epoch=e, step=values["step"], checkpoint=name, **metrics)
            if epochs:
                base[e] = metrics
            else:
                if set(base) != {7,9}:
                    raise ValueError("Missing preserved reference")
                for epoch, baseline in base.items():
                    row.update({f"{k}_minus_e{epoch}": v-baseline[k] for k,v in metrics.items()})
            rows.append(row)
    if len(rows) < 3:
        raise ValueError("Waiting for a scored comparison epoch")
    tmp = destination.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[-1]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(destination)
    return destination


if __name__ == "__main__":
    print(compare())
