"""Read-only replay of a fixed interval of published OpenASL BF16 cache shards."""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import orjson
import psutil
import torch

import vision_features as vf
from cache_attention import batch_spatial_attention
from download_qwen import DEST, REV


def now():
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_weights():
    manifest = json.loads((DEST.parent / "verified.json").read_bytes())
    if manifest["revision"] != REV:
        raise ValueError("Wrong pinned revision")
    mapping = json.loads((DEST / "model.safetensors.index.json").read_bytes())["weight_map"]
    weights = {v for k, v in mapping.items() if k.startswith("model.visual.")}
    expected = {x["rfilename"]: x["lfs"]["sha256"] for x in manifest["files"]
                if x["rfilename"] in weights}
    if not expected or {p: sha(DEST/p) for p in weights} != expected:
        raise ValueError("Original Qwen vision checkpoint failed its SHA-256 check")
    return expected


def read_shard(path):
    before = path.stat()
    data = path.read_bytes()
    header_size = int.from_bytes(data[:8], "little")
    if not 0 < header_size < 2**20:
        raise ValueError("Invalid header length")
    header = orjson.loads(data[8:8+header_size])
    metadata = header.pop("__metadata__")
    rows = orjson.loads(metadata["rows"])
    if metadata["revision"] != REV or set(header) != set(map(str, range(32))) or len(rows) != 32:
        raise ValueError("Unexpected revision, keys or metadata count")
    views = {}
    payload = memoryview(data)[8+header_size:]
    end = 0
    for key, spec in sorted(header.items(), key=lambda kv:kv[1]["data_offsets"][0]):
        lo, hi = spec["data_offsets"]
        shape = spec["shape"]
        if (spec["dtype"] != "BF16" or len(shape) != 2 or shape[1] != 4096
                or lo != end or hi-lo != shape[0]*4096*2 or hi > len(payload)):
            raise ValueError("Invalid BF16 offsets or dimensions")
        views[int(key)] = np.frombuffer(payload[lo:hi], dtype="<u2").reshape(shape)
        end = hi
    if end != len(payload) or path.stat().st_mtime_ns != before.st_mtime_ns:
        raise ValueError("Trailing data or changed file")
    return rows, views, hashlib.sha256(data).hexdigest(), len(data), before.st_mtime_ns


def compare_bits(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError(f"Tensor shape {actual.shape} versus expected {expected.shape}")
    # Preserve every bit including sign of zero. Reference features must be finite.
    return 0 if np.array_equal(actual, expected) else int(np.count_nonzero(actual != expected))


def audit_one(index, raw, records, model, processor, pool, issues):
    rows, views, file_hash, size, mtime = raw
    items = records[index]
    work = [pool.submit(vf.decode, item, "cpu") for item in items[:8]]
    reference = hashlib.sha256()
    stored = hashlib.sha256()
    values = wrong = differences = bad_meta = 0
    for start in range(0, 32, 4):
        vf.guard()
        batch = [job.result() for job in work[:4]]
        del work[:4]
        work.extend(pool.submit(vf.decode, item, "cpu") for item in items[start+8:start+12])
        # No hardware decoder, overlapped CUDA streams or cache writer in this path.
        encoded, grids = vf.encode(model, processor, batch, gpu_processor=True)
        if not torch.isfinite(encoded).all():
            raise ValueError("Non-finite replay")
        bits = encoded.view(torch.int16).numpy().view(np.uint16)
        offset = 0
        for j, (_, frames, ts) in enumerate(batch):
            k = start+j
            task, row = items[k]
            grid = [len(frames)//2, 14, 14]
            expected_meta = [task, row["dataset"], row["id"], row["sha256"], grid, frames, ts]
            metadata_ok = rows[k] == expected_meta and grids[j] == grid
            n = 49*grid[0]
            expected = bits[offset:offset+n]
            actual = views[k]
            errors = compare_bits(actual, expected)
            reference.update(expected)
            stored.update(actual)
            values += actual.size
            differences += errors
            offset += n
            if not metadata_ok or errors:
                wrong += 1
                bad_meta += int(not metadata_ok)
                issues.write(json.dumps(dict(shard=index, slot=k, clip=row["id"],
                                              metadata_ok=metadata_ok, differing_values=errors))+"\n")
                issues.flush()
        if offset != len(encoded):
            raise ValueError("Unexpected number of regenerated tokens")
    if (stored.digest() == reference.digest()) != (differences == 0):
        raise ValueError("Inconsistent bit comparison and payload digests")
    # Compare in RAM. The only digest retained per shard is of the original file.
    return dict(shard=index, clips=len(items), bytes=size, values=values, differing_values=differences,
                mismatched_clips=wrong, mismatched_metadata=bad_meta, file_sha256=file_hash, mtime_ns=mtime)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=int)
    parser.add_argument("last", type=int)
    parser.add_argument("--priority", type=int, help="Check the interruption boundary first")
    args = parser.parse_args()
    a, b = args.first, args.last
    pivot = args.priority if args.priority is not None else a
    if not 0 <= a <= pivot <= b:
        raise ValueError("Invalid inclusive interval")
    snapshot = json.loads((vf.RUN/"cache"/"progress.json").read_bytes())
    root = vf.OUT / vf.signature()
    if root != Path(snapshot["output"]):
        raise ValueError("Wrong cache signature")
    names = {i: root/f"sentences-{i:06}.safetensors" for i in range(a,b+1)}
    stamps = {i: path.stat().st_mtime_ns for i,path in names.items()}
    records = {i: [] for i in names}
    for j, item in enumerate(vf.rows("sentences")):
        i = j//32
        if i > b:
            break
        if i >= a:
            records[i].append(item)
    if any(len(group)!=32 or any(r["dataset"]!="openasl" for _,r in group) for group in records.values()):
        raise ValueError("This audit requires complete OpenASL shards")
    out = vf.RUN/"integrity"/dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True)
    info = dict(start=now(), pid=os.getpid(), first=a, last=b, priority=pivot, revision=REV,
                cache=str(root), snapshot=snapshot["completed"], source_manifest=sha(vf.SELECTION/"sentences_train.jsonl"),
                source_decode="cpu", batch=4, dtype="BF16", replay="non-streamed")
    print(out, info, flush=True)
    (out/"scope.json").write_text(json.dumps(info, indent=2))
    torch.set_num_threads(2)
    free, total = torch.cuda.mem_get_info()
    if free < 7*2**30 or psutil.virtual_memory().available < 31*2**30:
        raise RuntimeError("Insufficient room for concurrent verification")
    torch.cuda.set_per_process_memory_fraction(4*2**30/total)
    info["weights"] = verify_weights()
    vf.guard()
    model = vf.load_vision()
    batch_spatial_attention(model)
    processor = vf.Qwen3VLVideoProcessor.from_pretrained(DEST, local_files_only=True)
    print("Vision weights verified, replay starting", flush=True)
    order = list(range(pivot,b+1)) + list(range(a,pivot))
    totals = dict.fromkeys(("clips","values","bytes","mismatched_clips","differing_values","mismatched_metadata"), 0)
    started = time.monotonic()
    failed = []
    with (out/"shards.csv").open("x", newline="") as stream, (out/"issues.jsonl").open("x") as issues, \
            ThreadPoolExecutor(1) as reader, ThreadPoolExecutor(4) as pool:
        writer = None
        pending = reader.submit(read_shard, names[order[0]])
        for p, index in enumerate(order):
            current = pending
            if p+1 < len(order):
                pending = reader.submit(read_shard, names[order[p+1]])
            try:
                result = audit_one(index, current.result(), records, model, processor, pool, issues)
            except (ValueError, OSError, KeyError, IndexError) as exc:
                issues.write(json.dumps(dict(shard=index, error=str(exc)))+"\n")
                issues.flush()
                failed.append(index)
                print("FAILED",index,str(exc),flush=True)
                continue
            finally:
                del current
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(result))
                writer.writeheader()
            writer.writerow(result)
            stream.flush()
            for k in totals:
                totals[k] += result[k]
            elapsed = time.monotonic()-started
            r = totals["clips"]/elapsed
            progress = dict(**totals, checked=p+1, total=len(order), last_checked=index,
                            errors=failed, rate=round(r,2), remaining_s=round((len(order)-p-1)*32/r))
            (out/"progress.json").write_text(json.dumps(progress))
            if p%5 == 0 or p+1 == len(order) or result["mismatched_clips"]:
                print(now(), p+1, "/", len(order), index, totals["clips"], "clips", round(r,2),
                      "/s | mismatched", totals["mismatched_clips"], "| ETA",progress["remaining_s"], flush=True)
    changed = [i for i,path in names.items() if path.stat().st_mtime_ns!=stamps[i]]
    ok = not (failed or changed or totals["mismatched_clips"]) and totals["clips"]==len(names)*32
    report = dict(**info, **totals, end=now(), failed=failed, changed=changed, exact=ok)
    (out/"report.json").write_text(json.dumps(report, indent=2))
    print(report, flush=True)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
