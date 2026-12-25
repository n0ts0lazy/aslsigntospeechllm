"""Read-only diagnostics on committed translations. No training or selection inputs."""
from collections import Counter, defaultdict

from sacrebleu.metrics import CHRF


def repeated(text):
    words = text.lower().split()
    grams = Counter(zip(words, words[1:], words[2:], words[3:]))
    return max(grams.values(), default=0) >= 3


def summarize(manifest, docs, limit, panel):
    """Compare unedited outputs against the correct and a same-source reference.

    Select a different clip of similar duration without looking at any prediction.
    A positive margin is evidence of clip specificity, not semantic correctness.
    """
    groups = defaultdict(list)
    domains = defaultdict(list)
    for i, row in enumerate(manifest):
        if row.get("split", "val") != "val" or docs[i]["domain"] != row["dataset"]:
            raise ValueError("Expected matched validation rows")
        groups[row["dataset"], row["source"]].append(i)
        domains[row["dataset"]].append(i)
    metric = CHRF()
    matches = {}
    for group in groups.values():
        for i in group:
            row = manifest[i]
            candidates = [(abs(row["frames"] - manifest[j]["frames"]), j) for j in group
                          if row["sha256"] != manifest[j]["sha256"]
                          and row["text"].strip().casefold() != manifest[j]["text"].strip().casefold()]
            if candidates:
                _, j = min(candidates)
                pred = docs[i]["text"]
                own = metric.sentence_score(pred, [row["text"].strip()]).score
                other = metric.sentence_score(pred, [manifest[j]["text"].strip()]).score
                matches[i] = dict(other_index=j, own=own, other=other)

    def counts(indices):
        texts = Counter(docs[i]["text"] for i in indices)
        pairs = [matches[i] for i in indices if i in matches]
        gains = [pair["own"] - pair["other"] for pair in pairs]
        return dict(count=len(indices), repeated=sum(repeated(docs[i]["text"]) for i in indices),
                    reference_repeated=sum(repeated(manifest[i]["text"]) for i in indices),
                    capped=sum(docs[i]["tokens"] == limit for i in indices),
                    distinct=len(texts), most_frequent_count=max(texts.values()),
                    paired=len(pairs), wins=sum(x > 0 for x in gains), ties=sum(x == 0 for x in gains),
                    mean_sentence_chrf_gap=sum(gains) / len(gains) if gains else None)

    return dict(overall=counts(range(len(manifest))),
                domains={d: counts(ix) for d, ix in domains.items()},
                panel=[dict(index=i, domain=docs[i]["domain"], reference=manifest[i]["text"].strip(),
                            prediction=docs[i]["text"], comparison=matches.get(i)) for i in panel])
