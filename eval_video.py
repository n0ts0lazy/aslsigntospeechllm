"""Pixel-only benchmarking. No audio, subtitle tracks, remote judges or reference prompts."""

import collections
import gc
import hashlib
import io
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor

import av
import numpy as np
import torch

from download_qwen import DEST
from eval_baseline import Report
from eval_prepare import BASE, PANELS
from train_data import Clip, Prompt, Row
from train_pilot import transfer

VIDEO_TASKS = ("tempcompass", "vatex", "videohallucer")
MEMORY = {}


def decode(source, vf):
    # Seek by timestamp for long videos rather than materializing every frame.
    with av.open(source) as c:
        v = c.streams.video[0]
        v.codec_context.thread_count = 2
        start = v.start_time or 0
        duration = v.duration or int(c.duration / av.time_base / float(v.time_base))
        times, images = [], []
        for i in range(32):
            pts = start + int(duration * (i + 0.5) / 32)
            if i == 0 or float(v.time_base) * duration > 60:
                c.seek(pts, stream=v, backward=True)
                frames = c.decode(video=0)
                frame = next(frames)
            while frame.pts < pts:
                following = next(frames, None)
                if following is None:
                    break
                frame = following
            if frame.is_corrupt:
                raise ValueError("Invalid input frame")
            times.append(max(0.0, float((frame.pts - start) * v.time_base)))
            images.append(vf.fit(frame.to_ndarray(format="rgb24")))
        if times[-1] <= times[0] or not np.all(np.diff(times) >= 0):
            raise ValueError("Broken video timeline")
        return np.stack(images), list(range(32)), times


def prepare(tasks, resources):
    import vision_features as vf

    start = time.perf_counter()
    visual = vf.load_vision()
    processor = vf.Qwen3VLVideoProcessor.from_pretrained(DEST, local_files_only=True)
    for task in tasks:
        if task not in VIDEO_TASKS:
            continue
        rows = json.loads((PANELS / (task + ".json")).read_bytes())
        jobs = {r.get("video", r["id"]): r for r in rows}

        def read(item, task=task):
            name, r = item
            if task == "tempcompass":
                with zipfile.ZipFile(BASE / "TempCompass/tempcompass_videos.zip") as f:
                    src = io.BytesIO(f.read(f"videos/{name}.mp4"))
            else:
                src = str(BASE / r["path"])
                if task == "vatex":
                    with open(src, "rb") as f:
                        if hashlib.file_digest(f, "sha256").hexdigest() != r["sha256"]:
                            raise ValueError("VATEX clip changed")
            return name, decode(src, vf)

        with ThreadPoolExecutor(4) as pool:
            for name, decoded in pool.map(read, jobs.items()):
                resources.check()
                features, grids = vf.encode(visual, processor, [decoded], gpu_processor=True)
                row = Row("sentences", "val", 0, dict(dataset=task, id=name), "")
                MEMORY[task, name] = Clip(row, features, tuple(grids[0]), tuple(decoded[2]))
        print("Visual inputs", task, len(jobs), round(time.perf_counter() - start, 2), flush=True)
    del visual, processor
    gc.collect()
    torch.cuda.empty_cache()


def evaluate_video(task, stage, spec, rows, model, tok, resources):
    limit = 48 if task == "vatex" else 8
    h = hashlib.sha256()
    for key in sorted(k for k in MEMORY if k[0] == task):
        clip = MEMORY[key]
        h.update(str(clip.times).encode())
        h.update(clip.features.contiguous().view(torch.uint8).numpy().tobytes())
    spec.update(visual=h.hexdigest(), frames=32, limit=limit)
    report = Report(stage, task, spec, resources)
    template = Prompt(tok)
    marker = "<|vision_start|><|video_pad|><|vision_end|>"
    for r in rows:
        if r["id"] in report.items:
            continue
        start = time.perf_counter()
        clip = MEMORY[task, r.get("video", r["id"])]
        msg = [dict(role="user", content=[dict(type="video"), dict(type="text", text=r["prompt"])])]
        text = tok.apply_chat_template(
            msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        template.templates["sentences"] = text.split(marker)
        batch = transfer(template.batch([clip], with_target=False))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ids = model.generate(
                **batch,
                eos_token_id=template.stops,
                max_new_tokens=limit,
                bypass=stage != "D",
                guard=resources.check,
            )
        prediction = tok.decode(ids, skip_special_tokens=True).strip()
        pattern = {"videohallucer": r"^\s*(yes|no)\b"}.get(task, r"^\s*\(?([A-D])\b")
        match = re.match(pattern, prediction, re.I)
        option = match[1].upper() if match else None
        if task == "videohallucer" and option:
            option = option.lower()
        report.record(
            r["id"],
            start,
            text=prediction,
            tokens=len(ids),
            choice=option,
            correct=option == r["gold"] if "gold" in r else None,
        )
    results = list(report.items.values())
    scores = dict(
        capped=sum(r["tokens"] == limit for r in results), empty=sum(not r["text"] for r in results)
    )
    if task != "vatex":
        scores.update(
            accuracy=sum(r["correct"] for r in results) / len(rows),
            invalid=sum(r["choice"] is None for r in results),
        )
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r["category"]].append(report.items[r["id"]]["correct"])
        scores["groups"] = {k: sum(v) / len(v) for k, v in groups.items()}
        if task == "videohallucer":
            pairs = collections.defaultdict(list)
            for r in rows:
                pairs[r["id"].rsplit("_", 1)[0]].append(report.items[r["id"]]["correct"])
            if any(len(pair) != 2 for pair in pairs.values()):
                raise ValueError("Incomplete hallucination pairs")
            scores["both_correct"] = sum(map(all, pairs.values())) / len(pairs)
    return report, scores
