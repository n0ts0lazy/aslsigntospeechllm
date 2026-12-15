# Sign2Speech V2 local capacity estimate

> Historical hardware study. See the [README](README.md) for current cache behavior and the [training strategy](V2_TRAINING_STRATEGY.md) for pilot settings.

The [post-migration measurements](AFTER_MIGRATION.md) supersede the free-space and memory figures below. The original decoder benchmarks are preserved here.

15 December 2026 | Ryzen 9 7900X, 63.2 GiB usable RAM, RTX 4070 Ti SUPER, Windows

**Recommendation** — Use BF16 for the entire frozen visual cache on G, attention, the selected output head and compute. Use NF4 for the feed-forward weights. An optional higher-precision mix keeps the first two and last two feed-forward layers in BF16. Try it at one sentence per batch first. Neither precision choice has been validated for translation quality.

## Storage and memory

- The [selected split](SELECTION.md) contains 240,723 training examples. At the [current sampling settings](vision_features.py), each frame pair yields 49 × 4,096 × 2 bytes. The prior length census estimates 843,731,517,440 bytes (785.8 GiB). The cap of 32 frames per sentence, 16 per word and 2 per image gives an upper bound of 793.55 GiB before metadata.
- The Crucial BX500 SATA volume G holds 931.50 GiB. An empty volume would retain about 145.7 GiB after the expected tensor payload. Allow at least 855 GiB free before starting to cover the upper bound, metadata and 60 GiB reserve. At the check G had 682.93 GiB free, about 172.1 GiB short of this threshold. Wait for the migration to finish. Sources and prepared inputs belong on E.
- At the measured rates each task would average about 2.6–5.7 MB/s of feature reads if each item is read once. G averaged 195 MB/s during a 60-second system sample amid other disk activity. This is incidental throughput. Shuffle and prefetch 32-row shards or read only the needed ranges. Avoid fetching an entire shard for each example. A modest read-ahead buffer is enough. Maintain 20 GiB available RAM and 2.2 GiB available VRAM at all times.
- Total VRAM was 16,376 MiB (15.99 GiB). The theoretical maximum for the job is 13.79 GiB. After the probes, 14,864 MiB was free, leaving 12.32 GiB for new allocations after the reserve. Recheck live memory as applications change.

## Frozen decoder tests

All tests used the local Qwen3.5-9B-Base. Cached features allow the visual tower to be unloaded. The auxiliary multi-token predictor is excluded. The untied 147,456-row BF16 input and output matrices cost 1.125 GiB each. For these tests synthetic embedded inputs replaced the input lookup. A real implementation would keep the frozen input table in RAM. Only target positions go through the GPU output head.

| Feed-forward weights | Attention | GPU weights with head (GiB) | 1 × 1,024 peak reserved (GiB) | 2 × 1,024 peak reserved (GiB) |
|---|---|---:|---:|---:|
| BF16 | BF16 | 14.01 estimated | — | — |
| INT8 | BF16 | 9.52 measured | guard stopped probe | — |
| 28 NF4, 4 BF16 | BF16 | 8.17 measured | 9.35 | 10.20 |
| 32 NF4 | BF16 | 7.34 measured | 8.54 | 9.36 |
| INT8 | INT8 | 7.58 estimated | — | — |
| NF4 | INT8 | 5.40 estimated | — | — |
| NF4 | NF4 | 4.46 estimated | — | — |

Both tables on GPU would put BF16 decoder weights at 15.14 GiB, 1.35 GiB above the nominal job budget before activations. Moving input lookup to RAM still leaves 14.01 GiB, 0.22 GiB over. The INT8 test hit a CUDA allocation error under the probe's conservative limit of about 11.4 GiB. This leaves its unconstrained peak unknown. The INT8 kernels also cast BF16 input to FP16.

[Full-stack probe](tools/capacity/stack.py) used 32 frozen layers with checkpointing, synthetic BF16 inputs, target logits and an input derivative. No optimizer, weight gradients or updates. One warmup, three timed repetitions, median per batch. The environment used reference PyTorch implementations for causal convolution and gated delta rule. [Block probe](tools/capacity/blocks.py) and weight estimates cover six layouts.

| Input tokens / target positions | Batch | 32 NF4 seconds per batch | 28 NF4 + 4 BF16 seconds per batch |
|---|---:|---:|---:|
| 128 / 4 | 4 | 0.6235 | 0.5985 |
| 512 / 8 | 2 | 1.1994 | 1.1238 |
| 1,024 / 32 | 1 | 1.3667 | 1.2833 |
| 1,024 / 32 | 2 | 2.5818 | 2.5713 |

## Training projections

Assume 16M parameters across the new spatial and temporal modules plus 1.114M rank-8 query/value LoRA parameters. Allow 16 bytes per trainable parameter for weights, gradients and optimizer state (0.255 GiB), then another 1–2 GiB for extra activations, runtime and temporary allocations. These allowances remain unmeasured.

| Feed-forward mix | 1 × 1,024 estimated (GiB) | 2 × 1,024 estimated (GiB) |
|---|---:|---:|
| 32 NF4 | 9.79–10.79 | 10.61–11.61 |
| 28 NF4 + 4 BF16 | 10.60–11.60 | 11.45–12.45 |

Use gradient accumulation to target 16 examples per update. The higher-precision option has little margin at batch two. Keep the same precision within a run and lower the batch or pause when other programs need resources.

At the representative lengths above, 87,000 images in groups of four, 52,984 words in pairs and 100,739 sentences in pairs imply 48.7 h for 32 NF4 feed-forward layers and 47.9 h for the four-layer BF16 variant. The difference is small relative to run variability. A single sentence at a time in the four-layer BF16 variant gives 47.8 h overall with the same image and word batches. Allowing an illustrative 15–35% for loading, custom modules, optimizer and evaluation gives roughly 55–66 h for one pass. This excludes cache generation. Actual token lengths, generation during validation and other applications may change the result substantially.

The [curriculum](V2_TRAINING_STRATEGY.md) has no fixed draw budget yet. Per 100,000 sampled examples, the decoder alone at the measured batch sizes projects to 25–26 h for foundation, 31–32 h for translation and about 34 h for refinement. A real pilot is needed to measure training, validation and accuracy. No cache generation or training was launched for this estimate. The separate deployment target below 8 GB still needs an inference benchmark.
