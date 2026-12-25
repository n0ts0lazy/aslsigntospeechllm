"""Local suite adapters for the joint Qwen decoder. Scores only fixed panels."""

import json
import math
import time

import torch
import torch.nn.functional as F

from eval_baseline import Report, sha
from eval_prepare import PANELS, rank


def score(model, tok, sequences, resources):
    """Causal likelihood for unpadded targets, using right padding only after each answer."""
    resources.check()
    length = max(len(seq) - 1 for seq, _ in sequences)
    ids = torch.full((len(sequences), length), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(ids)
    labels = torch.full_like(ids, -100)
    for i, (seq, start) in enumerate(sequences):
        if not 0 < start < len(seq):
            raise ValueError("No continuation")
        ids[i, : len(seq) - 1] = torch.tensor(seq[:-1])
        mask[i, : len(seq) - 1] = 1
        labels[i, start - 1 : len(seq) - 1] = torch.tensor(seq[start:])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        attention = mask.cuda()
        pos = (attention.cumsum(1) - 1).clamp_min(0)
        output = model.decoder(
            inputs_embeds=model.lookup(ids.cuda()),
            attention_mask=attention,
            position_ids=pos.unsqueeze(0).expand(4, -1, -1),
            use_cache=False,
        )
        active = (labels != -100).cuda()
        hidden = output.last_hidden_state[active]
        target = labels.cuda()[active]
        losses = []
        for h, t in zip(hidden.split(128), target.split(128), strict=True):
            logits = model.head(h)[:, : model.text_rows]
            losses.append(F.cross_entropy(logits.float(), t, reduction="none"))
        nll = torch.cat(losses)
        if not torch.isfinite(nll).all():
            raise ValueError("Non-finite likelihood")
        return [v.double().sum().item() for v in nll.split([len(s) - p for s, p in sequences])]


def mcq(report, rows, model, tok, resources):
    prepared = []
    for r in rows:
        context = tok.encode(r["question"], add_special_tokens=False)
        choices = []
        for answer in r["choices"]:
            text = r["question"] + " " + answer
            seq = tok.encode(text, add_special_tokens=False)
            if seq[: len(context)] != context:
                raise ValueError("Token crossed answer boundary")
            choices.append((seq, len(context)))
        prepared.append((max(len(s) for s, _ in choices), r, choices))
    groups = []
    for width, r, choices in sorted(prepared, key=lambda x: x[0]):
        if not groups or (sum(len(c) for _, c in groups[-1]) + len(choices)) * width > 1100:
            groups.append([])
        groups[-1].append((r, choices))
    for group in groups:
        if all(r["id"] in report.items for r, _ in group):
            continue
        start = time.perf_counter()
        losses = score(model, tok, [c for _, choices in group for c in choices], resources)
        for r, choices in group:
            raw, losses = losses[: len(choices)], losses[len(choices) :]
            norm = [n / max(1, len(c)) for n, c in zip(raw, r["choices"], strict=True)]
            result = dict(
                gold=r["gold"],
                pred=raw.index(min(raw)),
                norm=norm.index(min(norm)),
                loss=raw,
                seconds=(time.perf_counter() - start) / len(group),
            )
            report.items[r["id"]] = result
        report.save()
    return {
        metric: sum(x[k] == x["gold"] for x in report.items.values()) / len(rows)
        for metric, k in (("acc", "pred"), ("acc_norm", "norm"))
    }


def wiki(report, rows, model, tok, resources):
    for r in rows:
        if r["id"] in report.items:
            continue
        start = time.perf_counter()
        ids = [tok.eos_token_id] + tok.encode(r["text"], add_special_tokens=False)
        loss = 0.0
        for offset in range(0, len(ids) - 1, 1024):
            loss += score(model, tok, [(ids[offset : offset + 1025], 1)], resources)[0]
        report.record(
            r["id"],
            start,
            nll=loss,
            tokens=len(ids) - 1,
            nbytes=r["nbytes"],
            words=r["words"],
            exact=tok.decode(ids[1:]) == r["text"],
        )

    def total(k):
        return sum(r[k] for r in report.items.values())

    return dict(
        bits_per_byte=total("nll") / (math.log(2) * total("nbytes")),
        word_perplexity=math.exp(total("nll") / total("words")),
        tokens=total("tokens"),
        exact=total("exact"),
    )


def words(stage, model, tok, resources):
    import validation_cache as vc
    import vision_features as vf
    from storage_paths import SELECTION
    from train_data import Prompt, Row, classifier, read_validation_clip, target_for
    from train_pilot import transfer

    mapping = classifier()
    root = vc.validated_folder(vf.OUT / vf.signature())
    groups = {}
    for i, line in enumerate((SELECTION / "words_val.jsonl").read_bytes().splitlines()):
        r = json.loads(line)
        groups.setdefault(r["dataset"], []).append(
            Row("words", "val", i, r, target_for("words", r, mapping))
        )
    rows = [r for k in sorted(groups) for r in sorted(groups[k], key=lambda r: rank(r.index))[:16]]
    prompt = Prompt(tok)
    spec = dict(
        inputs=sha([(r.index, r.record["sha256"], r.target) for r in rows]),
        cache=root.name,
        classifier=mapping["mapping_sha256"],
        count=len(rows),
        limit=16,
    )
    report = Report(stage, "words", spec, resources)
    for r in rows:
        if str(r.index) in report.items:
            continue
        start = time.perf_counter()
        clip = read_validation_clip(root, r)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = model.generate(
                **transfer(prompt.batch([clip], with_target=False)),
                eos_token_id=prompt.stops,
                max_new_tokens=16,
                bypass=stage != "D",
                guard=resources.check,
            )
        pred = tok.decode(ids, skip_special_tokens=True).strip()
        report.record(
            str(r.index),
            start,
            text=pred,
            category=r.source,
            correct=pred.casefold() == r.target.strip().casefold(),
        )
    scores = {}
    for k in groups:
        group = [r for r in report.items.values() if r["category"] == k]
        scores[k] = sum(r["correct"] for r in group) / len(group)
    report.save(
        dict(accuracy=sum(r["correct"] for r in report.items.values()) / len(rows), groups=scores)
    )
    print(stage, "words", scores, flush=True)


def evaluate(task, stage, model, tok, resources):
    if task == "words":
        return words(stage, model, tok, resources)
    rows = json.loads((PANELS / (task + ".json")).read_bytes())
    spec = dict(inputs=sha(rows), count=len(rows), version=1)
    if task in ("arc", "hellaswag", "wikitext"):
        report = Report(stage, task, spec, resources)
        result = (wiki if task == "wikitext" else mcq)(report, rows, model, tok, resources)
    else:
        from eval_video import evaluate_video

        report, result = evaluate_video(task, stage, spec, rows, model, tok, resources)
    if len(report.items) != len(rows):
        raise RuntimeError("Incomplete outputs")
    result["seconds"] = sum(r["seconds"] for r in report.items.values())
    report.data["hardware"] = resources.sample()
    report.save(result)
    print(stage, task, result, flush=True)
