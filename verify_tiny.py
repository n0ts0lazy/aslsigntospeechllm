"""Fit a train-only subset in memory. Discard every update before launching the pilot."""

import math
import random
from dataclasses import replace
from statistics import mean

import torch
from filelock import FileLock

import qwen_runtime
import validation_cache as vc
from benchmark_qwen import trainable_hash
from benchmark_update import audit, verify_restore
from control import RUN
from pilot_step import keep_activations, update
from train_data import Prompt, read_clip, select
from train_launch import completed_cache
from train_model import load_model
from train_pilot import Resources, Settings, microbatches, transfer
from train_vocab import VOCAB_DIR, load_map
from verify_pilot_parity import fixtures

OUT = RUN / "preflight/tiny_fit.json"


def controls(clips):
    """Permute full visual prompts within task. Keep each answer fixed."""
    result = []
    for c in clips:
        peers = [x for x in clips if x.row.task == c.row.task]
        i = next(i for i, x in enumerate(peers) if x is c)
        other = peers[(i + 1) % len(peers)]
        if other.row.target == c.row.target or other.row.split != "train":
            raise ValueError("Invalid negative control")
        result.append(replace(other, row=replace(other.row, target=c.row.target)))
    return result


@torch.inference_mode()
def test(model, clips, prompt, resources, *, generate=False):
    model.eval()
    losses, predictions = [], []
    for c in clips:
        resources.check()
        no_answer = prompt.batch([c], with_target=False)
        batch = prompt.batch([c])
        n = no_answer["input_ids"].shape[1]
        expected = prompt.tok.encode(c.row.target, add_special_tokens=False) + [prompt.eos]
        if (
            batch["labels"][0].tolist() != [-100] * n + expected
            or not torch.equal(no_answer["input_ids"], batch["input_ids"][:, :n])
            or not torch.equal(no_answer["position_ids"], batch["position_ids"][:, :, :n])
            or "labels" in no_answer
        ):
            raise ValueError("Answer span or position mismatch")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(**transfer(batch)).item()
            if not math.isfinite(loss):
                raise FloatingPointError("Invalid loss")
            losses.append(loss)
            if generate:
                pred = model.generate(
                    **transfer(no_answer),
                    eos_token_id=prompt.stops,
                    max_new_tokens=128,
                    guard=resources.check,
                )
                predictions.append(pred)
    return losses, predictions


def run():
    qwen_runtime.activate("fused")
    from transformers import AutoTokenizer

    import vision_features as vf

    cfg = Settings(kernel_profile="fused", gpu_lookup=True, preload=True, resident_blocks=8)
    root = vf.OUT / vf.signature()
    vc.verify_training(vc.train_snapshot(), {"training": str(root)})
    resources = Resources()
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    rows = fixtures(select("train", cfg.seed))
    rows = [rows[i] for i in (0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 22, 24, 26, 27, 28, 30)]
    clips = [read_clip(root, r) for r in rows]
    negatives = controls(clips)
    prompt = Prompt(AutoTokenizer.from_pretrained(VOCAB_DIR, local_files_only=True))
    model = load_model(load_map(), guard=resources.check)
    qwen_runtime.configure_decoder("fused")
    qwen_runtime.use_gpu_lookup(model, resources)
    keep_activations(model, cfg.resident_blocks if resources.free() >= 5.4 else 0)
    params = [p for p in model.parameters() if p.requires_grad]
    initial = model.trainable_state()
    opt = torch.optim.AdamW(params, lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 4))
    upload = torch.cuda.Stream()
    start = trainable_hash(model)
    before, _ = test(model, clips, prompt, resources)
    report = dict(
        passed=False,
        initial=start,
        cache=root.name,
        seed=cfg.seed,
        lr=cfg.lr,
        rows=[(r.source, r.index) for r in rows],
        initial_loss=mean(before),
        steps=[],
        checks=[],
    )
    print("Initial", start, "mean clip loss", mean(before), flush=True)
    vc.write_json(OUT, report)
    for step in range(1, 101):
        model.train()
        groups = microbatches(clips, cfg.max_microbatch, resources.batch_free, first=step == 1)
        loss, count, norm = update(
            model, opt, scheduler, groups, prompt, resources, upload, cfg.grad_clip
        )
        if step == 1:
            report["gradients"] = audit(model, initial)
        report["steps"].append(dict(step=step, loss=loss, tokens=count, norm=norm.item()))
        print(
            f"{step:3} | loss {loss:.5f} | {count} tokens | free {resources.free():.2f} GiB",
            flush=True,
        )
        vc.write_json(OUT, report)
        if step % 10 or (loss > 0.25 and step != 100):
            continue
        opt.zero_grad(set_to_none=True)
        after, tokens = test(model, clips, prompt, resources, generate=True)
        negative, _ = test(model, negatives, prompt, resources)
        exact = [
            prompt.tok.decode(pred, skip_special_tokens=True) == c.row.target
            for pred, c in zip(tokens, clips, strict=True)
        ]
        wins = sum(a < b for a, b in zip(after, negative, strict=True))
        result = dict(
            step=step,
            loss=mean(after),
            swapped_loss=mean(negative),
            wins=wins,
            exact=sum(exact),
            errors=[i for i, v in enumerate(exact) if not v],
            hardware=resources.sample(),
        )
        report["checks"].append(result)
        print(result, flush=True)
        vc.write_json(OUT, report)
        if (
            mean(after) < 0.1 * mean(before)
            and sum(exact) >= 15
            and wins >= 15
            and mean(negative) > mean(after) + 0.5
        ):
            report["reloaded"] = verify_restore(
                model, initial, opt, scheduler, resources, cfg, root.name
            )
            _, replay = test(model, clips, prompt, resources, generate=True)
            if tokens != replay:
                raise RuntimeError("Generated IDs changed after restore")
            model.restore_trainable(initial)
            if trainable_hash(model) != start:
                raise RuntimeError("Failed to reset training state")
            report.update(passed=True, replay_matched=len(replay), reset=True)
            vc.write_json(OUT, report)
            print("PASS | replay matched and all tiny updates discarded", flush=True)
            return
    raise RuntimeError("Tiny fit or alignment did not pass")


if __name__ == "__main__":
    completed_cache()
    with FileLock(RUN / "cache.lock", timeout=0), FileLock(RUN / "train.lock", timeout=0):
        run()
