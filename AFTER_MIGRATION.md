# Sign2Speech V2 after migration

> Historical hardware study. See the [README](README.md) for current cache behavior and the [training strategy](V2_TRAINING_STRATEGY.md) for pilot settings.

15 December 2026 | Native Windows | Hardware and storage measurements only

**Decision** — Keep the complete BF16 feature cache on G. Give the NVIDIA GPU the neural compute. The AMD integrated GPU can take a video decode stream, especially when the CPU is saturated. Try 20 CPU threads alongside it, with all 24 available. Recheck on actual clips before enabling this path.

## Available system resources

The 20-second sample after the synthetic benchmarks showed median CPU load of 8.2% and RTX load of 2%. The RTX had 0.990 GiB in use and 0.308 GiB reserved by the driver. Windows had 12.18 GiB of usable RAM occupied.

| Resource | Total | Available now | Available with the existing free-memory floors |
|---|---:|---:|---:|
| RTX 4070 Ti SUPER | 15.99 GiB | 14.69 GiB | 12.49 GiB |
| System RAM, 4 × 16 GiB DDR5 configured at 6,000 MT/s | 63.21 GiB usable | 51.03 GiB | 31.03 GiB |
| Integrated Radeon | 512 MiB reported dedicated | Separate D3D11 / OpenCL device | 0 GiB additional CUDA memory |
| E, Samsung 870 QVO | 1,863.00 GiB | 978.02 GiB | Source, software, models and checkpoints |
| G, Crucial BX500 | 931.50 GiB | 925.56 GiB | 865.56 GiB after the 60 GiB disk reserve |

The maximum allocation scenario assumes this desktop load stays steady. A practical high-load trial would target up to 13.5 GiB RTX and 44–46 GiB additional host memory. This leaves about 1.19 GiB GPU and 5–7 GiB RAM free. The configured 2.2 GiB GPU and 20 GiB RAM floors remain unchanged. If keeping those limits, aim below 12 GiB GPU and 28 GiB of additional RAM. Host RAM and integrated graphics cannot be added to the RTX CUDA device. All numbers include the observed desktop load once.

## What ran concurrently

The [Ryzen 9 7900X](https://www.amd.com/en/products/processors/desktops/ryzen/7000-series/amd-ryzen-9-7900x.html) has 12 cores and 24 threads. The [RTX 4070 Ti SUPER](https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4070-family/) exposed one CUDA device. The Radeon exposed an AMD OpenCL device and FFmpeg D3D11VA adapter 1002:164e. No model, optimizer, training inputs or features took part in the arithmetic and video tests.

| Concurrent matrix multiplication | RTX FP32 TFLOPS | CPU FP32 TFLOPS | AMD FP32 TFLOPS | Sum |
|---|---:|---:|---:|---:|
| 24 CPU threads, first trial | 29.309 | 1.345 | 0.125 | 30.780 |
| 12 CPU threads | 29.246 | 0.935 | 0.238 | 30.419 |
| 24 CPU threads, repeat | 29.014 | 1.294 | 0.141 | 30.449 |

Values are per-device rates on independent concurrent workloads. The sum measures available arithmetic throughput for those operations. It does not predict a single model's performance. The Radeon contributed about 0.4–0.5% in the 24-thread runs. Test sizes were 6,144 square on RTX, 4,096 on CPU, and 1,024 on the Radeon via a simple custom OpenCL kernel. FP32 tests disabled TF32. Each multiply-add counts as two operations. These are short tests, with no sustained thermal assessment.

| Concurrent workload | RTX BF16 TFLOPS | CPU FP32 TFLOPS | AMD 1080p H.264 FPS |
|---|---:|---:|---:|
| 24 CPU threads | 84.45 | 1.29 | 376 |
| 20 CPU threads | 85.10 | 1.34 | 405 |

The BF16 GEMM used 8,192 square matrices. The video test used 1,080 frames with hardware download to system memory while both matrix workloads ran. Rates with different units or precision are reported separately. These two short trials suggest comparing 20 and 24 threads under sustained load.

For a separate 180-frame synthetic H.264 stream, [FFmpeg D3D11VA](https://www.ffmpeg.org/ffmpeg.html) produced the same SHA-256 as software decode after conversion to the same YUV420p layout. The standalone median including startup was 314 FPS on Radeon versus 372 FPS on a single CPU decoder thread. A persistent AMD worker could free a CPU thread. Real-clip accuracy, timestamp parity and overall speedup remain unverified. The current cache implementation uses CPU PyAV decode. No Radeon pipeline was enabled.

## Migrated data and storage

Read-only [selection verification](verify_selection.py) matched the saved audit. The output write was redirected to an in-memory comparison. All 327,031 manifest rows were accounted for, including 240,723 train, 15,655 validation, 38,620 test, 28 diagnostics and 32,005 exclusions. No selected file or archive member was missing. There were no repeated recorded SHA-256 hashes among active selections or tracked sources shared across active splits. This check used recorded hashes and verified inventory. It did not rehash the entire media library or identify visually similar encodings.

Three matching CSV files remain under G:\sign2speech\dataset, totaling 8,960 bytes. Their SHA-256 hashes match the E copies. No dataset or cache files were changed. E holds 237.17 GiB of dataset files, including 19.80 GiB of V2 preparation and manifests. The V2 project occupies another 24.50 GiB including 18.00 GiB of model files.

The estimate joins training selection rows to source frame counts for isolated words. Each sampled pair contributes 49 × 4,096 × 2 bytes. The [current extraction policy](vision_features.py) caps words at eight pairs and sentences at sixteen pairs. Images contribute one pair.

| Dataset | Training examples | BF16 feature GiB |
|---|---:|---:|
| OpenASL | 69,693 | 414.06 |
| How2Sign | 31,046 | 180.76 |
| ASL Citizen | 40,154 | 120.09 |
| WLASL | 11,938 | 35.69 |
| ASL Alphabet | 87,000 | 32.52 |
| MS-ASL | 892 | 2.67 |
| Total | 240,723 | 785.79 |

Projected feature payload is 843,731,517,440 bytes in 7,524 shards. G would retain 139.78 GiB before metadata, or 79.78 GiB above the disk reserve. Even if every example reached the frame cap, the payload would be 793.55 GiB, leaving 132.01 GiB. Combined dataset, V2 project and expected tensors total 1,047.45 GiB (1.023 TiB) before headers and future checkpoints.

## Full-use scenario

- **Cache phase** — The [existing extractor](feature_cache.py) has a 12-worker ceiling, GPU batch four and a 35% GPU allocator limit, about 5.6 GiB. A later performance trial could compare 8, 12, 16 and 20 decode workers and cost-bounded GPU batches of 4 and 8, with the Radeon on one compatible high-resolution stream. Confirm frame indices, timestamps, pixels and features before changing the pipeline. Do not assume that each CPU thread should hold a whole decoded 1080p clip.
- **Cached training phase** — Shard reads from G and CPU prefetch supply the RTX. The visual tower can be unloaded. The Radeon has no regular video decoding role in this phase. A modest read-ahead buffer is sufficient. Spare RAM can stay available for filesystem caching. Use the frozen input embedding table in system RAM and compute logits only for target positions.
- **Throughput** — Previous [frozen decoder measurements](CAPACITY.md) favor one 1,024-token sentence, two 512-token words or four 128-token images per microbatch, with accumulation toward 16 examples. One pass at the four-layer BF16 mix projected to about 55–65 hours including an assumed 15–35% overhead. The mixed hardware tests do not justify a faster training ETA. Prior cache logs showed 6.2–6.7 sentence rows/s in short bursts. If repeated for all rows that would imply 10–11 hours. The actual task mix and new storage arrangement have not been timed.

| Feed-forward precision with BF16 attention | Estimated VRAM for one 1,024-token sentence | Interpretation |
|---|---:|---|
| 4 BF16 / 28 NF4 | 10.60–11.60 GiB | Prior synthetic decoder measurement plus estimated training overhead |
| 8 BF16 / 24 NF4 | 11.46–12.46 GiB | Very little margin with the existing desktop floor |
| 12 BF16 / 20 NF4 | 12.29–13.29 GiB | Higher-precision trial if operating with reduced reserves |
| 18 BF16 / 14 NF4 | 13.55–14.55 GiB | At the edge of available VRAM |
| 32 BF16 | 16.47–17.47 GiB | About 1.78–2.78 GiB over current free VRAM |

Except for the four-layer measurement, these estimates add 0.209 GiB per feed-forward block restored to BF16 to the previous 32-NF4 projection. Temporary buffers can change as precision changes. The all-BF16 model would require additional CPU offload or a different memory strategy. Higher precision has no demonstrated quality or throughput advantage yet. The separate deployment target under 8 GB remains untested.

No cache extraction, training, file migration or runtime configuration change was performed.
