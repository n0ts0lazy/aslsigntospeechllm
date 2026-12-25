"""Compare 32 training fixtures to native Qwen preprocessing on CPU."""
from collections import Counter
import json
from types import SimpleNamespace

import psutil
from safetensors import safe_open
import torch

from control import RUN
from download_qwen import DEST, REV
from train_data import BLOCK, PROMPTS, Prompt, read_clip, select
from train_vocab import VOCAB_DIR, load_map
import validation_cache as vc


def fixtures(rows):
    """Span the duration-stratified How2Sign draw plus all five smaller pilot draws."""
    if any(r.split != "train" for r in rows):
        raise ValueError("Only training examples are allowed")
    pool = [r for r in rows if r.source == "how2sign"]
    if len(pool) != 1024:
        raise ValueError("Expected the fixed pilot draw")
    chosen = [pool[round(i * (len(pool) - 1) / 7)] for i in range(8)]
    chosen.extend(r for r in rows if r.source != "how2sign")
    expected = {"how2sign": 8, "openasl": 8, "asl-citizen": 6,
                "wlasl": 4, "ms-asl": 2, "asl-alphabet": 4}
    if Counter(r.source for r in chosen) != expected or len({(r.task, r.index) for r in chosen}) != 32:
        raise ValueError("Unexpected or repeated training fixture")
    return chosen


def presentation_clock(times):
    """Losslessly encode decoded PTS for the processor's integer-ticks / rate API.

    This clock represents the sampled timestamps, not a guessed constant source FPS.
    """
    if not times or times[0] != 0 or list(times) != sorted(times):
        raise ValueError("Invalid presentation times")
    rate = max(t.as_integer_ratio()[1] for t in times)
    return [int(t * rate) for t in times], float(rate)


def native_inputs(processor, task, pixels, times):
    from transformers.video_utils import VideoMetadata

    still = task == "alphabet"
    message = [{"role": "user", "content": [
        {"type": "image" if still else "video"}, {"type": "text", "text": PROMPTS[task]}]}]
    text = processor.tokenizer.apply_chat_template(
        message, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if still:
        data = processor(text=[text], images=[pixels[0]], do_resize=False, return_tensors="pt")
        return data, data.image_grid_thw, data.pixel_values
    indices, rate = presentation_clock(times)
    meta = VideoMetadata(total_num_frames=len(times), fps=rate, frames_indices=indices)
    data = processor(text=[text], videos=[pixels], video_metadata=[meta], do_sample_frames=False,
                     do_resize=False, cap_pixels_per_frame=False, return_tensors="pt")
    return data, data.video_grid_thw, data.pixel_values_videos


def check_prompt(data, prompt, mapping, clip):
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model

    class Positions:
        config = SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))
        get_vision_position_ids = Qwen3_5Model.get_vision_position_ids

    batch = prompt.batch([clip], with_target=False)
    actual = [mapping.original(i) for i in batch["input_ids"][0].tolist()]
    if actual != data.input_ids[0].tolist() or not torch.equal(data.attention_mask, batch["attention_mask"]):
        raise ValueError("Native prompt differs after restoring original IDs")
    rope, _ = Qwen3_5Model.get_rope_index(
        Positions(), data.input_ids, data.mm_token_type_ids,
        image_grid_thw=data.get("image_grid_thw"), video_grid_thw=data.get("video_grid_thw"),
        attention_mask=data.attention_mask)
    if not torch.equal(rope, batch["position_ids"][1:]):
        raise ValueError("Native video or image positions differ")


def compare(row, root, processor, prompt, mapping):
    import vision_features as vf

    clip = read_clip(root, row)
    frames, indices, times = vf.decode((row.task, row.record), device="cpu")
    with safe_open(root / row.shard, framework="pt", device="cpu") as shard:
        saved = json.loads(shard.metadata()["rows"])[row.index % BLOCK]
    if saved[5:] != [indices, times]:
        raise ValueError("Sampled frame indices or timestamps differ from the cache")
    pixels = torch.from_numpy(frames).permute(0, 3, 1, 2)
    data, grid, values = native_inputs(processor, row.task, pixels, times)
    # Frozen extraction uses two identical frames for stills. The original
    # processor uses its image path. Compare the actual normalized patch values.
    video = processor.video_processor(videos=[pixels], do_sample_frames=False, do_resize=False,
                                      cap_pixels_per_frame=False, return_tensors="pt", device="cpu")
    if (grid.tolist() != [list(clip.grid)] or not torch.equal(grid, video.video_grid_thw)
            or not torch.equal(values, video.pixel_values_videos) or not torch.isfinite(values).all()):
        raise ValueError("Native patch grid or pixels differ from the cache preprocessing path")
    check_prompt(data, prompt, mapping, clip)
    return clip, grid, values


def run():
    import vision_features as vf
    from transformers import AutoProcessor, AutoTokenizer

    torch.set_num_threads(1)
    if hasattr(psutil, "BELOW_NORMAL_PRIORITY_CLASS"):
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    if psutil.virtual_memory().available < 24 * 2**30:
        raise MemoryError("Insufficient room above the desktop reserve")
    root = vf.OUT / vf.signature()
    vc.verify_training(vc.train_snapshot(), {"training": str(root)})
    rows = fixtures(select("train", 42))
    processor = AutoProcessor.from_pretrained(DEST, local_files_only=True)
    prompt = Prompt(AutoTokenizer.from_pretrained(VOCAB_DIR, local_files_only=True))
    mapping = load_map()
    for row in rows:
        if psutil.virtual_memory().available < 22 * 2**30:
            raise MemoryError("Protecting desktop RAM")
        try:
            compare(row, root, processor, prompt, mapping)
        except Exception as error:
            raise RuntimeError(f"Failed {row.source} {row.task} offset {row.index}") from error
    report = dict(revision=REV, cache=root.name, seed=42, sources=Counter(r.source for r in rows),
                  checked=len(rows), source_hashes=True, frame_indices_and_pts=True,
                  native_patch_inputs=True, original_prompt_ids=True, multimodal_positions=True,
                  gpu_logits_checked=False)
    folder = RUN / "preflight"
    folder.mkdir(parents=True, exist_ok=True)
    vc.write_json(folder / "processor_parity.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run()
