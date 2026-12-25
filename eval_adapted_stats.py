"""Paired, source-clustered bootstrap for the frozen local development panels."""

import math
import os
import sys
from collections import defaultdict

import numpy as np
from sacrebleu.metrics import BLEU, CHRF

from eval_adapted import ROOT, check, read
from eval_prepare import PANELS, SUITE

N = 2000


def resample(keys, strata=None, seed=42):
    """Row 0 is the observed sample. Use the same draws for all model variants."""
    rng = np.random.default_rng(seed)
    strata = np.asarray(strata if strata is not None else [1] * len(keys))
    weights = np.ones((N + 1, len(keys)))
    for domain in np.unique(strata):
        selected = strata == domain
        groups, idx = np.unique(np.asarray(keys)[selected], return_inverse=True)
        m = len(groups)
        draws = rng.multinomial(m, np.full(m, 1 / m), N)
        weights[1:, selected] = draws[:, idx]
    return weights


def avg(w, x):
    return w @ np.asarray(x, dtype=float) / w.sum(axis=1)


def translations(rows, docs, semantics):
    result = {}
    for seed, d in enumerate(("how2sign", "openasl"), 42):
        items = [r for r in rows if r.source == d]
        ids = [str(r.index) for r in items]
        w = resample([r.record["source"] for r in items], seed=seed)
        refs = [[r.target for r in items]]
        for s, pred in docs.items():
            hyps = [pred[k]["text"] for k in ids]
            for metric, key in ((CHRF(), "chrf"), (BLEU(), "bleu")):
                stats = np.asarray(metric._extract_corpus_statistics(hyps, refs))
                draws = np.array(
                    [
                        metric._compute_score_from_stats(v.tolist()).score
                        for v in w @ stats
                    ]
                )
                result[s, d + "_" + key] = draws
            result[s, d + "_bleurt"] = avg(w, [semantics[s][k] for k in ids])
    for s in docs:
        for k in ("chrf", "bleu", "bleurt"):
            result[s, k] = (result[s, "how2sign_" + k] + result[s, "openasl_" + k]) / 2
    return result


def cider(docs):
    """Recalculate the reference IDFs on each resample. Check against pycocoevalcap."""
    sys.path.insert(0, str(SUITE))
    os.environ["PATH"] = (
        str(ROOT / ".cache/eval-java/jdk4py/java-runtime/bin")
        + os.pathsep
        + os.environ["PATH"]
    )
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.cider.cider_scorer import precook
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

    rows = read(PANELS / "vatex.json")
    keys = [r["id"] for r in rows]
    w = resample([r["path"] for r in rows])
    check((w.sum(1) == len(rows)).all(), "VATEX repeated video")
    tokenizer = PTBTokenizer()
    ref = tokenizer.tokenize(
        {r["id"]: [{"caption": t} for t in r["refs"]] for r in rows}
    )
    hyp = {
        s: tokenizer.tokenize({k: [{"caption": doc[k]["text"]}] for k in keys})
        for s, doc in docs.items()
    }
    rc = [[precook(t) for t in ref[k]] for k in keys]
    hc = {s: [precook(hyp[s][k][0]) for k in keys] for s in docs}
    # Each column counts the number of sampled clips containing that reference n-gram.
    lookup = {
        ng: i
        for i, ng in enumerate(sorted({g for group in rc for c in group for g in c}))
    }
    mat = np.zeros((len(keys), len(lookup) + 1))
    for i, group in enumerate(rc):
        for c in group:
            for g in c:
                mat[i, lookup[g]] = 1
    idf2 = np.square(math.log(len(rows)) - np.log(np.maximum(1, w @ mat))).T.copy()

    def total(c, n, other=None):
        return sum(
            (
                idf2[lookup.get(g, -1)]
                * t
                * (min(t, other[g]) if other is not None else t)
                for g, t in c.items()
                if len(g) == n and (other is None or g in other)
            ),
            np.zeros(N + 1),
        )

    def length(c):
        return sum(x for k, x in c.items() if len(k) == 2)

    out = {s: np.zeros(N + 1) for s in docs}
    for i, group in enumerate(rc):
        for n in range(1, 5):
            norms = [total(c, n) for c in group]
            for s, hyps in hc.items():
                h = hyps[i]
                nh = total(h, n)
                for c, nr in zip(group, norms):
                    den = np.sqrt(nh * nr)
                    score = total(c, n, h) / np.where(den > 0, den, 1)
                    penalty = math.exp(-((length(h) - length(c)) ** 2) / 72)
                    out[s] += (
                        score * penalty * w[:, i] * (10 / (4 * len(group) * len(rows)))
                    )
    for s in docs:
        for idx in (0, 1, N):
            ids = np.repeat(keys, w[idx].astype(int))
            official, _ = Cider().compute_score(
                {i: ref[k] for i, k in enumerate(ids)},
                {i: hyp[s][k] for i, k in enumerate(ids)},
            )
            check(abs(official - out[s][idx]) < 1e-9, "CIDEr bootstrap validation")
    return out


def samples(data, stages, scores, sentences, words):
    def items(s, t):
        return data[s, t]["results"]

    out = {}
    for t in ("arc", "hellaswag", "tempcompass", "videohallucer", "wikitext", "words"):
        panel = read(PANELS / (t + ".json")) if t != "words" else []
        ids = [r["id"] for r in panel]
        if t == "words":
            ids = list(items("A", t))
            w = resample(
                [words[int(k)]["source"] for k in ids],
                [words[int(k)]["dataset"] for k in ids],
            )
        else:
            groups = [
                r["video"].rsplit("_", 1)[0]
                if t == "videohallucer" and r["category"] == "semantic_detail"
                else r.get("video", r["id"])
                for r in panel
            ]
            w = resample(groups)
        for s in stages:
            pred = items(s, t)
            vals = [pred[k] for k in ids]
            if t in ("arc", "hellaswag"):
                for x, r in zip(vals, panel):
                    check(
                        x["gold"] == r["gold"]
                        and x["pred"] == np.argmin(x["loss"])
                        and x["norm"]
                        == np.argmin(
                            [
                                n / max(1, len(c))
                                for n, c in zip(x["loss"], r["choices"], strict=True)
                            ]
                        ),
                        "Choice mismatch",
                    )
                for name, key in (("pred", "acc_pct"), ("norm", "acc_norm_pct")):
                    out[s, t, key] = 100 * avg(w, [x[name] == x["gold"] for x in vals])
            elif t == "wikitext":
                for x, r in zip(vals, panel):
                    check(
                        x["nbytes"] == r["nbytes"] and x["words"] == r["words"],
                        "Text mismatch",
                    )
                loss = w @ [x["nll"] for x in vals]
                out[s, t, "bits_per_byte"] = loss / (
                    math.log(2) * (w @ [x["nbytes"] for x in vals])
                )
                out[s, t, "detokenized_bpb"] = loss / (
                    math.log(2) * (w @ [len(r["text"].encode()) for r in panel])
                )
                out[s, t, "word_perplexity"] = np.exp(
                    loss / (w @ [x["words"] for x in vals])
                )
            else:
                for r in panel:
                    x = pred[r["id"]]
                    check(x["correct"] == (x["choice"] == r["gold"]), "Answer key")
                out[s, t, "accuracy_pct"] = 100 * avg(w, [x["correct"] for x in vals])
                if t == "videohallucer":
                    pairs = defaultdict(list)
                    for i, k in enumerate(ids):
                        pairs[k.rsplit("_", 1)[0]].append(i)
                    check(
                        len(pairs) == 40
                        and all(
                            len(pair) == 2 and groups[pair[0]] == groups[pair[1]]
                            for pair in pairs.values()
                        ),
                        "Incomplete pair",
                    )
                    pw = w[:, [idx[0] for idx in pairs.values()]]
                    out[s, t, "paired_pct"] = 100 * avg(
                        pw,
                        [
                            all(vals[i]["correct"] for i in idx)
                            for idx in pairs.values()
                        ],
                    )
    for s, vals in cider({s: items(s, "vatex") for s in stages}).items():
        out[s, "vatex", "CIDEr"] = vals
    tr = translations(
        sentences,
        {s: items(s, "asl") for s in stages},
        {s: data[s, "bleurt"]["scores"]["items"] for s in stages},
    )
    for (s, k), vals in tr.items():
        out[s, "asl", k] = vals
    for (s, t, k), array in out.items():
        check(
            np.isfinite(array).all() and abs(array[0] - scores[s][t, k]) < 1e-8,
            f"Recompute {s} {t} {k}",
        )
    return out
