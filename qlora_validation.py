"""Post-Base validation with one visual upload per clip and serial greedy by default."""

from collections import defaultdict
from contextlib import closing
from itertools import batched
import math
import time

import torch

from grounding_panel import ValidationPanel
from train_pilot import Meter, transfer, translation_scores, validation_targets


def _join(prompts):
    # Stack independently built multimodal positions. Never pad a recurrent
    # prompt or carry positions across clips.
    if any("labels" in p or not p["attention_mask"].all() for p in prompts):
        raise ValueError("Unpadded, unlabeled prompts required")
    if len(prompts) == 1:
        return transfer(prompts[0])
    return transfer(dict(
        input_ids=torch.cat([p["input_ids"] for p in prompts]),
        attention_mask=torch.cat([p["attention_mask"] for p in prompts]),
        position_ids=torch.cat([p["position_ids"] for p in prompts], dim=1),
        features=[p["features"][0] for p in prompts],
        grids=[p["grids"][0] for p in prompts],
    ))


@torch.inference_mode()
def greedy(model, inputs, stops, limit, guard):
    """Compact completed rows, including Qwen convolution and recurrent state."""
    if model.training or not stops or limit != 128 or "labels" in inputs:
        raise ValueError("Expected the fixed validation protocol")
    embeds = model.embed(**inputs)
    pos = inputs["position_ids"]
    mask = inputs["attention_mask"]
    width, prefix = mask.shape
    mask = mask.new_ones((width, prefix + limit))
    active = list(range(width))
    answers = [[] for _ in active]
    cache = None
    for step in range(limit):
        guard()
        out = model.decoder(inputs_embeds=embeds, attention_mask=mask[:len(active), :prefix+step],
                            position_ids=pos, cache=cache, use_cache=True)
        cache = out.cache
        logits = model.head(out.last_hidden_state[:, -1:])[..., :model.text_rows]
        # One host transfer for the group, including the finite-logit check.
        ids = logits.argmax(-1).masked_fill(~torch.isfinite(logits).all(-1), -1)
        keep = []
        for i, token in enumerate(ids.flatten().tolist()):
            if token < 0:
                raise FloatingPointError("Non-finite validation logits")
            if token not in stops:
                answers[active[i]].append(token)
                keep.append(i)
        if not keep or step + 1 == limit:
            break
        pos = pos[..., -1:] + 1
        if len(keep) < len(active):
            index = torch.tensor(keep, device=ids.device, dtype=torch.long)
            cache.reorder_cache(index)
            ids = ids.index_select(0, index)
            pos = pos.index_select(1, index)
            active = [active[i] for i in keep]
        embeds = model.lookup(ids)
    return answers


def _score_group(run, clips, prompts, group, panel, width, audit):
    inputs = _join([prompts[i] for i in group])
    stops, limit = run.prompt.stops, run.cfg.max_new_tokens
    guard = run.resources.check
    # A singleton has nothing to batch. Use the reference directly in both
    # audit and production so an unmatched tail never needs a second decode.
    candidates = greedy(run.model.model, inputs, stops, limit, guard) if len(group) > 1 else None
    for j, i in enumerate(group):
        clip = clips[i]
        args = dict(input_ids=inputs["input_ids"][j:j+1],
                    attention_mask=inputs["attention_mask"][j:j+1],
                    position_ids=inputs["position_ids"][:, j:j+1].contiguous(),
                    features=[inputs["features"][j]], grids=[clip.grid],
                    eos_token_id=stops, max_new_tokens=limit, guard=guard)
        if candidates is None or audit:
            pred = run.model.generate(**args)
            if candidates is not None and pred != candidates[j]:
                run.mismatch_rows.append(clip.row.index)
        else:
            pred = candidates[j]
        guard()
        # Only the frozen feature tensor is shared. Build teacher-forced IDs,
        # positions and labels separately, after the prediction is complete.
        batch = run.prompt.batch([clip])
        labeled = validation_targets(batch, args)
        loss = run.model(**labeled).item()
        if not math.isfinite(loss):
            raise FloatingPointError("Invalid validation loss")
        text = run.prompt.tok.decode(pred, skip_special_tokens=True)
        panel.observe(clip, run.model, args, labeled, pred, text, loss, run.prompt.tok)
        yield i, (text, len(pred), loss, int((batch["labels"] != -100).sum()))


def predictions(run, width, audit, panel, stream):
    """Keep only CPU results between groups and emit them in validation order."""
    if width not in (1, 2, 4) or run.cfg.mtp_mode != "off":
        raise ValueError("Validation requires ordinary greedy decoding")
    for clips in batched(stream, 32):
        groups = defaultdict(list)
        prompts = []
        for i, clip in enumerate(clips):
            if clip.row.split != "val" or clip.row.task != "sentences":
                raise ValueError("Expected validation sentences only")
            p = run.prompt.batch([clip], with_target=False)
            prompts.append(p)
            groups[clip.grid, p["input_ids"].size(1)].append(i)
        results = {}
        for indices in groups.values():
            # Prediction lengths from the frozen parent are scheduling hints
            # only. The reference text never controls grouping or stopping.
            if width > 1:
                indices.sort(key=lambda i: run.parent_lengths[clips[i].row.index])
            for group in batched(indices, width):
                results.update(_score_group(run, clips, prompts, group, panel, width, audit))
        for i, clip in enumerate(clips):
            yield clip, results[i]


@torch.inference_mode()
def validate_qlora(run, epoch, width, *, audit):
    """Keep loss, controls, score aggregation and checkpoint selection per clip."""
    run.model.eval()
    meter = Meter(run, "validation", epoch, len(run.val_clips))
    panel = ValidationPanel(run.val_clips)
    pairs, quality = defaultdict(list), {}
    run.predictions = []
    capped = 0
    with closing(run.val_clips.from_index(meter.done)) as stream, torch.autocast("cuda", dtype=torch.bfloat16):
        for clip, (text, length, loss, count) in predictions(run, width, audit, panel, stream):
            pairs[clip.row.source].append((text, clip.row.target))
            run.predictions.append(dict(index=clip.row.index, domain=clip.row.source,
                                        text=text, tokens=length, loss=loss))
            capped += int(length == run.cfg.max_new_tokens)
            done = meter.done + 1
            if done == meter.total or (len(pairs) == 2 and done % 64 == 0):
                scores = translation_scores(pairs)
                quality = dict(chrf=scores["chrf"], bleu=scores["bleu"], scored=done,
                               how2sign=scores["domains"]["how2sign"]["chrf"],
                               openasl=scores["domains"]["openasl"]["chrf"])
            meter.log(1, count, loss, **quality)
            # Finish reporting the already computed window. Never checkpoint
            # speculative controls or comparisons beyond the durable prefix.
    if meter.done != meter.total:
        raise ValueError("Incomplete validation")
    order = {p["index"]: i for i, p in enumerate(run.predictions)}
    panel.rows.sort(key=lambda p: order[p["index"]])
    run.grounding_controls = panel.rows
    run.stale = 0 if scores["chrf"] > run.best else run.stale + 1
    run.best = max(run.best, scores["chrf"])
    scores.update(val_loss=meter.weighted / meter.tokens, hit_generation_limit=capped,
                  token_mismatches=run.mismatch_rows if audit else None,
                  val_seconds=time.monotonic() - meter.start, step=run.step, **run.train_stats,
                  best=run.best, stale=run.stale, grounding_panel=panel.summary())
    return scores
