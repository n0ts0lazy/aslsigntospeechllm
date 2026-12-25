# Post-Base QLoRA performance plan

23 December 2026 · RTX 4070 Ti SUPER, 16 GiB · GPU load test and validated pilot

The reference below is an estimate for a full post-Base epoch with 16,000 training draws and all 1,962 validation clips. The current LoRA trainer, its journal and its checkpoints remain separate.

## Measured pilot results

Epoch 15 led all 18 LoRA epochs on equal-domain validation chrF. Epoch 18 scored 17.5830. The selected parent and its original predictions remain under `preserved_weight/v2_base/`. The 200-update pilot and the full experiment each start independently from that parent.

| Validation measure | LoRA epoch 15 | QLoRA pilot |
|---|---:|---:|
| Mean chrF | 17.9858 | 17.9042 |
| How2Sign chrF | 18.3516 | 18.4677 |
| OpenASL chrF | 17.6200 | 17.3408 |
| BLEU | 1.6304 | 1.6331 |
| BLEURT-20 on CPU | 0.32149 | 0.31937 |
| Repeated translations | 262 | 260 |
| Predictions reaching the token limit | 124 | 117 |
| Correct video preferred over swapped video | 25/36 | 25/36 |
| Correct order preferred over reversed order | 18/36 | 18/36 |

The pilot established feasibility. It did not establish better translation quality. Across 2,000 paired bootstrap draws of source recordings within each validation domain, the 95% interval for the change in mean chrF was −0.317 to +0.128. BLEURT declined slightly, with a corresponding interval of −0.00383 to −0.00051. These intervals reflect variation across validation sources for the saved outputs. They do not measure variation across training seeds. Keep epoch 15 as the baseline and review OpenASL and semantic accuracy at each full validation.

The synthetic test took 11.77 seconds per warm update. Real pilot training took 40m 16s, averaging 12.06 seconds per update after two warmups. Validation took 1h 11m for 1,962 clips. CPU scoring finished separately. All 199 subsequent CPU windows were ready when requested. The committed pilot preserved all 44 parent tensors and contained 192 adapter tensors with matching optimizer state. The local comparison is in `runs/qlora96/handoff/pilot-review-c6b79261ade4.json`.

## December 23 handoff

The user's selection rule for this run supersedes the earlier global-best proposal. [Parent selection](qlora_base.py) requires 18 completed validation records and an empty in-flight journal. Choose epoch 18 only if its unrounded equal-domain chrF exceeds every earlier epoch. Otherwise choose epoch 15, even if 17 wins. Record the actual global leader separately. A verified fallback copy of 15 protects it from the original trainer's retention policy. Only a finalized manifest authorizes loading QLoRA. Recompute both candidates' chrF and BLEU from all 1,962 saved predictions and match CPU BLEURT and repetition reports by checkpoint digest. The local comparison file records the change from epoch 1 and the difference between 15 and 18.


### Targeted training changes

The LoRA review found 230 repeated translations at epoch 16, down from 262 at 15, while chrF decreased from 17.9858 to 17.7068. Correct video beat swapped video in 25 of 36 controls in both epochs. Correct order beat reversed order in 18 of 36 at 15 and 20 of 36 at 16. The [targeted recipe](qlora_targets.py) addresses these limitations without changing the frozen V2 Base or the validation protocol.

- Check eligible long How2Sign translations for repetition every eight updates. Retain the reference-protected token and word penalties.
- Every fourth window, allow one selected anchor with a directional or sequencing cue to use reversed temporal blocks as its negative. Preserve all 49 spatial positions inside each of the 16 merged slices. This tests ordering at the cached temporal resolution.
- On alternating windows, consider one same-recording, similar-duration training clip with shared context and different content words. Use it only when pooled visual similarity is higher than for the ordinary donor. This is a heuristic. The cached features and caption overlap cannot prove a particular signer expressed an opposing meaning.
- Keep the original positive draws, number of negative pairs, loss weights, 10% sentence history dropout, 16-clip token normalization and LR schedule within each recipe. Record temporal pairs, semantic proposals and accepted proposals in `alignment.targeted`. Use `targeted=False` for the original supervision control. Judge translation quality only on held-out validation.

### Performance and training sequence

1. [Synthetic load](qlora_load.py) uses the real frozen model, all 96 feed-forward adapters, temporary BF16 shards on G and E, 12 optimizer updates, eight synthetic validation clips and a save/reload check. Discard all synthetic parameters. Report time including input stalls after two warmup updates, peak memory, alignment replay error and successful restoration under `runs/qlora96/load/`. These inputs cannot predict translation quality or actual validation duration.
2. Compare training time to epoch 15's 11.779 s per update plus the modeled 30% upper overhead, about 15.31 s. If slower, compare CPU preloading on and off, full GPU lookup in both modes and fixed 12- and eight-block retention. Require a faster warm mean and median, then repeat the fastest candidate and reference in reverse order. Keep the reference if the gain fails to repeat. A failed correctness check needs investigation.
3. [Launch](qlora_start.py) the verified recipe for a 200-update pilot with the native zero-adapter parity check, full validation and a separate journal. The initial peak LR is 2e-5. [CPU scoring](qlora_score.py) writes BLEURT and repetition diagnostics to the run's `scores/` after a validation commit. Compare these with the parent and inspect the grounding panel before scaling.

### Eight-epoch restart

The first three-epoch attempt stopped at step 16 with no validated child. Its logs remain separate. The new run starts from LoRA epoch 15 with fresh adapters, AdamW, sampler state and a new schedule. It continues the training draw offsets from that parent. Each epoch uses 16,000 draws and 1,000 optimizer updates. Warm up linearly from 5e-8 on update 1 to 2e-5 on update 400, then use cosine decay to zero after update 8,000. Each completed validation compares the equal-domain chrF against the best score in this QLoRA run. The first epoch establishes the comparison score. Three consecutive epochs without a strict improvement trigger early stopping. The parent remains the separate comparison baseline.


## Latest evidence from LoRA refinement

I compared the first 320 completed training updates in full mode in the local `runs/full/` files. The sampler changes the actual clips each epoch. The comparison matches progress and resource policy, without controlling for clip content or other applications.

| Local source and measure | Epoch 15 | Epoch 17 |
|---|---:|---:|
| `throughput.csv` cumulative tokens/s | 25.607 | 26.712 |
| Cumulative clips/s | 1.401 | 1.466 |
| Elapsed seconds per 16 draws | 11.417 | 10.911 |
| `hardware.csv` average GPU load | 94.82% | 96.01% |
| Average device memory used | 14.93 GiB | 14.34 GiB |
| `loader.csv` total raw window wait | 0.521 s | 0.470 s |
| 99th percentile raw wait | 1.09 ms | 0.73 ms |
| 99th percentile update time | 14.13 s | 14.38 s |

The observed **4.31% higher token rate** cannot establish a cause. The longest raw wait in the later sample was 0.317 s. Eliminating all 0.470 s of raw waits in about 3,492 s could recover only **0.014%** of that interval. A short dashboard window of three updates or 30 validation clips can exaggerate bursts. Mapped pages may still fault during pinning. Prompt preparation, CUDA waits, generation length and telemetry also contribute outside the raw wait measurement.

| Completed LoRA epoch from `epochs.csv` | Training | Validation | Combined |
|---|---:|---:|---:|
| 14 | 3h 00m 34s | 56m 32s | 3h 57m 06s |
| 15 | 3h 16m 19s | 56m 26s | 4h 12m 45s |
| 16, mixed modes | 4h 24m 45s | 55m 12s | 5h 19m 57s |

For planning, epoch 15 is the closer workload reference. Assuming 10%, 20% or 30% more time for both phases with 16 blocks gives **4.63, 5.06 or 5.48 hours** for QLoRA96. Those percentages are sensitivity inputs. With epoch 15's phase shares, doubling all validation throughput alone would save 28m 13s and improve overall throughput 12.6%. A 15% gain would require validation alone to run 2.41× as fast or training alone to run 1.20× as fast. The earlier translation-phase scenarios below use a different mix.

## Passes and stopping criteria

1. **Ordered loading.** [Window preparation](qlora_pipeline.py) uses four readers, one [CPU batch worker](qlora_preload.py) and one upload worker. The next 16 clips can be assembled in RAM while the GPU runs the current update. The sampler thread selects pairs only for the active window. Selected negatives run on the reader pool once per first selected occurrence. The upload executor remains FIFO. An exception drains outstanding work before the next attempt.
2. **Tokenization and logging.** Keep up to 256 exact rendered visual prompts as immutable token tuples. Each call gets a new list. Different timestamps get different keys. Labels, visual tensors and position tensors stay outside that cache. Set `overlap=False` to compare the original preparation route. The worker records the scalar already returned by the optimizer once after success. The `pipeline` metrics separate raw waits, first and total host time awaiting input, alignment logging and telemetry. First-input time is a subset of total input time. CPU waits cannot measure all GPU stalls.
3. **Compute and validation.** Retain adaptive blocks, the BF16 row cache and full-mode fusion. Use one visual transfer per clip. A singleton in a grouped audit directly uses the serial reference. Any multi-clip candidate must pass the serial audit below. Keep greedy serial validation as the default.

Keep four readers until new timings show input starvation. There is no continuous feature writer in this stage. The small CSV writes now have separate timings. Checkpoint publication and sleep writes must finish before their respective acknowledgments. An extra writer queue, more pinned batches, speculative alignment, new kernels or larger validation groups need evidence from an authorized real-device comparison. Compare identical draws and output coverage, p50/p95/p99 update latency, peak memory, gradient and prediction parity, and phase totals. Never infer a QLoRA speedup from LoRA telemetry.

## Current post-Base settings

The [worker](qlora_stage.py) now targets **16 resident blocks**. The eight-block configuration below remains the comparison point. All 32 blocks participate in forward and backward passes at every setting. A resident block retains its intermediate tensors for backward, avoiding recomputation.

| Blocks kept | Earlier LoRA time for two updates | Modeled QLoRA training allocation with cached lookup | Illustrative epoch including validation |
|---:|---:|---:|---:|
| 8 | 18.12 s | 10.50 GiB | 5h 12m |
| 12 | 17.52 s | 11.44 GiB | 5h 04m |
| 16 | 17.02 s | 12.38 GiB | 4h 57m |

The last column applies the earlier training ratios to the 5% training gain and 2× affected validation work scenario below. Holding 16 throughout would save about 15 minutes per epoch against eight in that scenario. Serial validation is still the default. The 4h 57m case requires additional gains that have yet to be demonstrated. No speed credit is assigned to lookup caching, queue depth or thread reuse.

### GPU allocation

The [placement code](qlora_memory.py) keeps a complete 147,456 × 4,096 BF16 input table in RAM. The training GPU cache holds 40,960 rows (320 MiB) plus an int64 ID map (1.125 MiB). This reduces lookup storage from 1,152 MiB by **830.875 MiB**. The [training vocabulary audit](VOCABULARY.md) motivated the capacity. Cache slots fill on demand using the actual compact IDs. An unseen token loads its exact BF16 row. Overflow rebuilds the slots from the current request, with a host fallback if one request exceeds capacity. The classifier, tokenizer, full GPU output projection and labels stay unchanged.

Each epoch starts with an empty map. Cache membership requires device synchronization and misses require host transfers. For validation the worker can release the cache and use the full GPU table if memory allows. In-window repetition probes keep the training placement. Setting `cache_rows=0` selects full GPU lookup for comparison. A real memory failure retains the rollback to the last fully validated epoch and reduced-memory retry with CPU lookup, one-clip batches, no upload lookahead and full recomputation.

Between optimizer updates the worker chooses 16, 12 or eight blocks using available GPU memory plus reusable allocator blocks. The initial estimate uses the prior LoRA peak, estimated adapter tensors and the lookup saving. Later training peaks can increase the estimate. This is a scheduling heuristic. It excludes desktop use and cannot guarantee that allocations will succeed. Set `adaptive=False` for a fixed `resident` comparison. Compare identical draw windows and check the distribution of `resident_updates`, cache misses and replay errors before accepting a faster configuration.

### Shared loader and validation

The QLoRA worker enters the existing [training I/O context](train_data.py) through [memory_exit](train_pilot.py). Full mode enables `cpu_preload=True` by default. The first update after startup or wake uses the existing prompt path. A single persistent CPU worker prepares the next complete 16-clip update with an independent tokenizer loaded from the same local vocabulary. It pins the BF16 features in host memory and builds the IDs, masks, labels and multimodal positions with the native prompt builder. The 64-clip lookahead budget covers up to 48 additional raw reads plus 16 clips being prepared. One 16-clip window holds up to 98 MiB of BF16 features. The active and next windows can therefore hold 196 MiB of pinned features combined, plus the separate raw queue, transient source mappings, tokenizer and text tensors.

The live trainer chooses microbatch sizes using current GPU memory. It trims each group to the same width as the original builder, preserves stable draw order for equal lengths and omits history dropout for groups without eligible sentences. Repetition probes build fresh, unlabeled inputs. Only one microbatch may be ahead on CUDA. Alignment, negative selection, dropout draws and token normalization remain local to the active update. The preloader drains on exit and rebuilds from the confirmed cursor after wake. Prepared data is absent from checkpoints and sleep images.

When RAM cannot accommodate another worst-case window the worker skips advance assembly. Reduced-memory recovery uses the existing single-clip path. Set `cpu_preload=False` to isolate this optimization while keeping the other overlap changes. The [offline tests](test_qlora_preload.py) compare the native positions, masks, labels and other tensors for synthetic clips across microbatch sizes. They simulate pinned storage with a CPU copy. Actual pinning and GPU throughput remain unmeasured.

In the epoch's `pipeline` metrics, `cpu_ready / cpu_windows` measures the fraction of prepared windows ready on arrival. `cpu_raw_s` and `cpu_build_s` count background work. `cpu_wait_s` and `cpu_max_wait_s` measure total and longest foreground waits for that work, including any exposed raw wait. Avoid adding overlapping counters. Compare wall time on identical draws with and without preloading. Saving two minutes over 1,000 updates would require hiding about 120 ms per update. Earlier LoRA input timings ranged around 44–110 ms per update in the small fused preflights. No two-minute gain has been credited. BLEURT stays CPU-only and outside this queue.

The worker records total and longest waits for a raw training window, updates by resident count, input cache statistics and validation placement in epoch metrics. Window wait measures how long the consumer waits on ordered CPU reads. It excludes prompt assembly, CUDA transfers and backward computation. [Validation](qlora_validation.py) uploads each grid once and reuses the same device tensor for the per-clip reference loss. At most 11.74 GiB of duplicate transfers disappear per full validation. Generation receives prompt-only IDs and positions. Teacher-forced inputs are built separately after generation.

## Earlier translation-phase estimates

The four completed Translation epochs in the local `runs/full/epochs.csv` give a starting point. They used the current visual and Q/V adapters, 16 resident decoder blocks and serial greedy validation.

| Epoch | Training seconds | Validation seconds |
|---|---:|---:|
| 7 | 12,978 | 4,697 |
| 8 | 11,541 | 4,758 |
| 9 | 11,366 | 4,656 |
| 10 | 13,677 | 5,418 |
| Mean | 12,390 | 4,882 |

The mean was **4.80 h**, including 28.3% validation. The next stage uses a higher sentence share, different trainables and potentially different output lengths. The earlier local comparison in `runs/preflight/grounding-20261219-150912/comparison.jsonl` took 17.02 s with 16 resident blocks and 18.12 s with eight, averaging the two eight-block trials. Peak allocated memory fell from 12.23 to about 10.82 GiB. This was a small comparison on the earlier model. Gradient norms and update hashes varied. Treat the 1.41 GiB difference as a planning input only.

Assume the 6.45% training overhead of keeping eight blocks, then allow an illustrative 10%, 20% or 30% additional cost across both phases. That yields **5.52, 6.02 or 6.53 hours** per unoptimized QLoRA epoch. These are sensitivity cases. No observed QLoRA overhead is available.

## What would produce a 15% gain?

For the middle case, use `hours = 4.397 / training_speedup + 1.627 × (1 − f + f / decode_speedup)`. Here `f` is the share of validation time that actually speeds up. The scenarios assume 75% for illustration. Single-clip reference loss, grounding controls, input preparation and scoring still consume time. Timings exclude initialization, parity checks, checkpoint publication and separate BLEURT work.

| Training throughput | Affected validation work | Hours per epoch | Minutes saved | Total throughput gain |
|---:|---:|---:|---:|---:|
| 1.00× | 1.00× | 6.02 | 0 | — |
| 1.03× | 1.60× | 5.44 | 35 | 10.8% |
| 1.05× | 1.80× | 5.27 | 45 | 14.3% |
| 1.05× | 2.00× | 5.20 | 49 | 15.7% |
| 1.10× | 2.00× | 5.01 | 61 | 20.1% |

At **5.20 h**, the wall-time reduction is **13.6%** against the 6.02 h assumption. Three to five epochs would take about **15.6–26.0 h** and save 2.5–4.1 h before checks and interruptions. That case still takes about 24 minutes longer per epoch than the recent LoRA mean. At the same rates the 10–30% overhead cases span 4.77–5.64 h per epoch.

**Limits.** To improve total throughput 15% with training unchanged, the entire validation phase needs to run 1.93× as fast. With validation unchanged, training needs 1.22×. Even instantaneous validation would improve the middle case by only 37%. A 100% gain requires an epoch under or equal to 3.01 h. With validation twice as fast, training must also double. The available evidence does not support that claim.

## Optimization choices

1. **Reduce adapter work.** [QLoRA layers](qlora_layers.py) keep all 96 A/B pairs independent. The optimized path leaves activations in BF16, uses FP32 trainable parameters and expresses expansion, scaling and residual addition as one `addmm`. Training keeps separate dropout masks for gate, up and down, including the no-gradient contrastive replay. In evaluation only, gate and up share one packed input projection. BF16 adapter copies are invalidated on mode changes and restore.
2. **Keep the existing objective.** [Stage training](qlora_stage.py) uses adaptive microbatches, GPU embedding lookup, pinned one-batch lookahead, fused Qwen kernels, multi-tensor gradient normalization and fused AdamW. Set `optimized=False` for separate residual math and `fused_optimizer=False` for ordinary optimizer operations. The options are independent. No time saving is assigned to optimizer fusion alone. A [previous update comparison](V2_TRAINING_STRATEGY.md#full-update-and-generation-checks) showed little benefit. Epoch 10 logged 1,993 contrastive pairs in 1,000 updates. Skipping wrong-video passes or repetition checks would change the objective.
3. **Batch matching prompts.** [Optional validation](qlora_validation.py) groups up to two or four prompts with matching grid and token length inside a 32-clip window. The window holds at most 196 MiB of BF16 visual features, excluding reader lookahead. Parent prediction lengths help pair clips of similar expected duration. A completed row exits through the hybrid cache's reorder operation. Keep each row's own multimodal positions, EOS, 128-token cap and original reporting order. Never use reference lengths for grouping. Use serial validation by default.

### Why grouping is worth investigating

The existing `runs/full/validation.csv` has a one-second timestamp per clip. For epochs 8–10, consecutive timestamp differences total 14,831 s. As a scheduling exercise, charge each group the duration of its slowest row. Sorting within windows of 32 uses **the preceding epoch's** clip time as a proxy for predicted length. The implementation uses parent-generated token counts. Both use only information available before the next decode.

| Scheduling exercise | Sum of group maxima | Ratio to serial |
|---|---:|---:|
| Consecutive groups of four | 6,792 s | 2.18× |
| Pairs sorted by prior duration | 9,535 s | 1.56× |
| Groups of four sorted by prior duration | 6,048 s | 2.45× |

This optimistic arithmetic ignores exact-length bucket fragmentation, serial work, timer rounding, cache reordering, additional GPU cost per batch and changing translation lengths. It describes overlap potential only. A grouped audit runs both decoders and costs extra time. If batch-dependent rounding changes a single output token, retain serial scoring.

### Operation and memory accounting

- A straightforward adapter uses A, B, scale and add. Counting those tensor operations gives 384 per decoder pass. The optimized expressions use 192 in training and 160 in evaluation. This count excludes casts, dropout, packing, backward, the NF4 matrix operations and attention. Backend kernel counts and elapsed time can differ. The rank-8 multiplies add only 0.2604% of the dense feed-forward multiply count, but small GEMMs and memory traffic can dominate their wall cost.
- At 1,053 tokens, avoiding explicit FP32 input conversions removes up to 2.57 GiB of cumulative temporary writes across all 32 blocks in a forward pass. The separate BF16 expansion and scaled output would each cover about 1.80 GiB. Actual device traffic depends on the implementation. These cumulative figures cannot be subtracted from peak VRAM.
- New FP32 weights and gradients each use 48 MiB. Two Adam moments use 96 MiB. Freezing the inherited modules avoids approximately 193 MiB of parent gradients and moments, leaving the persistent change near −1 MiB. The optional evaluation cast cache adds 24 MiB. Frozen parent weights stay resident.
- For a longest pilot input, one BF16 dropped input plus one byte of mask per element gives `1,053 × (4,096 + 4,096 + 12,288) × 3` bytes per retained block. Eight blocks cost approximately 0.48 GiB and 16 cost 0.96 GiB under that assumption. Activations, workspaces and desktop use make the actual peak uncertain. Keep genuine OOM rollback and avoid a fixed VRAM cap.

## Activation and verification after V2 Base

1. Finish the original curriculum and preserve the user-selected parent under the December 23 rule above. Its local `preserved_weight/v2_base/manifest.json` needs `version=1`, `finalized=true`, `epoch`, `step`, `signature`, `checkpoint` (original filename), `selection` and `sha256`. Keep the verified bundle beside the manifest. The stage reads the completed original journal in read-only mode.
2. The separate Python entry point is `qlora_stage.run_stage(recipe)`. A `Recipe` requires peak LR, epoch budget and patience. Defaults select a 200-update pilot, up to 16 resident blocks, the 40,960-row cache, the optimized implementation and serial validation. Use qlora_start.py with the verified load report. A full run requires a separate recipe with `pilot=False`. Its journal and telemetry live under `runs/qlora96/` keyed by the parent digest and recipe.
3. At step zero, compare every generated token on the fixed 36-clip grounding panel before and after attaching adapters. Compare reference and optimized updates on matching real draws. Inspect losses, replay error, gradients, parameter deltas and peak allocated and device-wide memory. New A gradients may be zero at the first update because B starts at zero. Check both A and B after further updates. Checkpoint a validated pilot and confirm clean reload, interruption rollback and reduced-memory retry before scaling.
4. For grouped decoding use an audited pilot at the chosen width. It must match all 1,962 serial outputs at the token level. A matching pilot journal is required to disable that audit. Recheck serial results at candidate selection because equality at an earlier checkpoint cannot guarantee future equality. Keep MTP off. Reconfirm quality, BLEURT and semantic controls separately. The current BLEURT observer watches the original full-run folder.
5. Compare elapsed time for identical coverage and output lengths. Promote a faster path only after output and recovery checks pass. Keep V2 Base unchanged and test data sealed.
