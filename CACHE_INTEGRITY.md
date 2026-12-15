# OpenASL cache integrity check

15 December 2026 · Local time IST · Passed

**All 11,040 clips in 345 files matched the reconstructed BF16 tensors bit for bit.** This covered 35,155,714,048 values in 65.49 GiB of files. No source, timing, grid, or tensor mismatches were found.

| Interval | Sentence file IDs | Files | Clips | BF16 values checked | Mismatched clips |
|---|---|---:|---:|---:|---:|
| During backlog buildup | 001325–001518 | 194 | 6,208 | 19,833,368,576 | 0 |
| Pending at producer pause | 001519–001582 | 64 | 2,048 | 6,468,689,920 | 0 |
| After resume through cutoff | 001583–001669 | 87 | 2,784 | 8,853,655,552 | 0 |

## Method

The audit used training manifest offsets and the original training shard order. It checked the vision checkpoint file against its pinned SHA-256, read and hashed every selected source video, decoded on CPU, and re-encoded with frozen Qwen vision in the original groups of four using the non-streamed execution path. It compared source IDs, SHA-256, frame indices, timestamps, grids, dtype, dimensions and every raw BF16 bit, including signed zero. It also checked for nonfinite replay output, file length, contiguous tensor offsets and stable modification times.

[Replay code](verify_cache_range.py) checks a fixed interval. This result covers that interval only. It does not measure translation accuracy.
