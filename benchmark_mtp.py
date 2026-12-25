"""CUDA decode comparison using real held-out ASL prompts. No reference answers or test data."""
import argparse
import hashlib
import time
from filelock import FileLock
import torch

from control import RUN
from train_data import Prompt, select, read_validation_clip
from train_model import load_model
from train_pilot import Resources, Settings, transfer
from train_vocab import VOCAB_DIR, load_map
import qwen_mtp
import qwen_runtime
import validation_cache as vc


def run(per_domain, limit, modes):
    qwen_runtime.activate("fused")
    import vision_features as vf
    from transformers import AutoTokenizer
    cfg = Settings()
    resources = Resources()
    root = vc.validated_folder(vf.OUT / vf.signature())
    rows = select("val", cfg.seed)
    examples = []
    for name in ("how2sign", "openasl"):
        group = [read_validation_clip(root, r) for r in rows if r.source == name]
        group.sort(key=lambda c: len(c.features))
        if not 1 <= per_domain <= len(group):
            raise ValueError("Invalid domain sample count")
        examples.extend(group[round(i*(len(group)-1)/max(per_domain-1, 1))] for i in range(per_domain))
    prompt = Prompt(AutoTokenizer.from_pretrained(VOCAB_DIR, local_files_only=True))
    torch.manual_seed(cfg.seed)
    model = load_model(load_map(), guard=resources.check).eval().requires_grad_(False)
    calls = qwen_runtime.configure_decoder("fused")
    qwen_runtime.use_gpu_lookup(model, resources)
    draft = qwen_mtp.load_draft(model, resources)
    report = dict(device=torch.cuda.get_device_name(), limit=limit, conv_calls=calls, results=[],
                  draft_parameters=sum(p.numel() for p in draft.parameters()))
    print("Draft loaded", report["draft_parameters"], resources.sample(), flush=True)
    path = RUN / "preflight" / f"mtp_recurrent_{per_domain}x{limit}.json"
    path.parent.mkdir(exist_ok=True, parents=True)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i, clip in enumerate([examples[0], *examples]):
            batch = transfer(prompt.batch([clip], with_target=False))
            args = dict(**batch, eos_token_id=prompt.stops, max_new_tokens=limit if i else 5,
                        guard=resources.check)
            answers = {}
            for mode in modes if i % 2 == 0 else reversed(modes):
                stats = dict(proposed=0, accepted=0)
                torch.cuda.synchronize()
                start = time.perf_counter()
                if mode == "greedy":
                    result = model.generate(**args)
                else:
                    result = qwen_mtp.generate(model, draft, **args, stats=stats, serial=mode=="serial")
                torch.cuda.synchronize()
                seconds = time.perf_counter()-start
                answers[mode] = result
                report["results"].append(dict(warmup=i == 0, mode=mode, source=clip.row.source,
                    index=clip.row.index, prompt=batch["input_ids"].size(1), generated=len(result),
                    digest=hashlib.sha256(str(result).encode()).hexdigest(), seconds=seconds,
                    **stats, hardware=resources.sample()))
            for entry in report["results"][-len(modes):]:
                entry["match"] = answers[entry["mode"]] == answers["greedy"]
                print(i, entry["mode"], round(entry["seconds"], 3), entry["generated"],
                      entry["match"], entry["accepted"], entry["proposed"], flush=True)
            vc.write_json(path, report)


def main(per_domain=2, limit=32, modes=("greedy", "pair", "serial")):
    with FileLock(RUN / "cache.lock", timeout=0), FileLock(RUN / "train.lock", timeout=0):
        run(per_domain, limit, modes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-domain", type=int, default=2)
    parser.add_argument("--limit", type=int, default=32)
    args = parser.parse_args()
    main(args.per_domain, args.limit)
