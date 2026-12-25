# Sign2Speech V2 training strategy

21 December 2026 · Current 18-epoch run produces V2 Base · Post-Base QLoRA covers all 96 MLP projections

[Architecture](V2_ARCHITECTURE.md) · [Selection](SELECTION.md) · [Budget](V2_VRAM_PLANNER.html)

**Decision.** Finish the current run under its existing [curriculum](#multi-task-curriculum), including Refinement. Keep the 18,000-step cosine schedule, 900-step warmup, phase-local patience of five, current losses and validation protocol intact. Select **Sign2Speech V2 Base** at the end. The next run trains all 96 feed-forward QLoRA adapters together. This plan schedules no jobs.

## Selecting V2 Base

1. **Wait for the run to finish.** Epoch 18 is the planned endpoint. If the existing phase rules shorten the curriculum, use the completed run. A crash or incomplete validation leaves the run pending.
2. **Select across the entire active lineage.** Rank committed epochs in `runs/full/control.sqlite` by the unrounded mean of How2Sign and OpenASL validation chrF, with each dataset weighted 50%. Use the trainer's retained global best on an exact tie. Include the common ancestors recorded in this journal. Keep discarded attempts, other historical branches and the pilot outside this ranking. The final epoch is eligible on the same terms as earlier epochs.
3. **Verify the winner.** Match its epoch, step, signature, filename and SHA-256 to the [journal](epochs.py). Check the 1,739 How2Sign and 223 OpenASL predictions, corresponding validation manifests and [scoring protocol](V2_EVALUATION.md). Attach full BLEURT, BLEU-4, validation loss, repetitions, generation limits and per-domain reports. These diagnostics inform subsequent experiments. Macro chrF remains the selection metric. Resolve missing or inconsistent artifacts before designating the winner.
4. **Preserve a local reference.** After selection, save a verified copy of the winning bundle and its evaluation records under `preserved_weight/v2_base/`. Record its configuration, source hashes, ancestry, tokenizer, processor, row maps, classifier and learned modules in a versioned manifest. Reference the pinned Qwen weights and frozen feature store by revision and signature. Verify the copied digest and reproduce fixed validation outputs after a clean reload. Keep the latest recovery state and the selected base distinct when their epochs differ. Keep model files, maps and logs local.

If the highest-scoring checkpoint still produces incorrect meanings, it remains the experiment baseline. Readiness for general ASL use requires separate evidence. Keep all 3,286 test examples sealed until the final model and export configuration are fixed.

## Layer-by-layer fine-tuning

**The first post-Base stage is joint QLoRA across all 32 blocks.** Fit rank-8, alpha-16, dropout-0.05 adapters on the gate, up and down projections. Train only these 12,582,912 new parameters. Freeze the learned visual modules, all 16 parent Q/V adapters and the upstream weights. See the [layer map](V2_ARCHITECTURE.md#layer-map) and [pipeline estimates and acceptance checks](QLORA96.md).

| Step | Proposed operating point | Decision |
|---|---|---|
| Import | Verified winner, 32-frame BF16 features, compact tokenizer and original row maps | Require equivalent outputs before updating any weight |
| Feasibility | Separate 200-update pilot with effective batch 16, adaptive microbatches and up to 16 resident blocks. Cache 40,960 BF16 input rows on the GPU with the full table in CPU memory. | Compare against eight fixed resident blocks using the same 3,200 draws and validation protocol. Check gradients, memory, restart and elapsed time |
| Fine-tune | Up to 8 epochs, 16,000 draws and 1,000 updates per epoch. Fresh AdamW with 400 warmup updates to 2e-5, then cosine decay through update 8,000 | Restart from V2 Base (LoRA epoch 15). Stop after three consecutive validations without higher mean chrF within the new run |
| Validate | All 1,962 validation clips every epoch. Serial greedy is the default | Rank by equal-domain chrF. Check semantic accuracy, repetition and retention before promoting a child |

Continue the draw offsets from the winning epoch. Use the Refinement mix of 1% ASL Alphabet, 5% ASL Citizen, 3% WLASL, 1% MS-ASL, 35% How2Sign and 55% OpenASL. Keep the 10% sentence-history dropout, paired contrastive loss, repetition penalty and word-loop detection. Use training features on G and validation features on E. No test rows enter this stage.

**Throughput options.** Target 16 resident blocks and adjust between 16, 12 and eight only between optimizer updates as memory allows. Keep eight fixed for the comparison. The GPU cache holds 40,960 BF16 input embedding rows. Fetch misses from the full 147,456-row CPU table to preserve vocabulary coverage. Keep true OOM recovery. The [optional grouped decoder](qlora_validation.py) uses equal-length prompts, independent recurrent state and per-clip EOS. Require full token agreement in a matched pilot before using its unaudited mode. Keep the 36-example grounding controls and teacher-forced losses per clip. Return to serial validation on disagreement.

**Conditional follow-up.** Revisit temporal, spatial or attention adapters selectively if the joint pass leaves specific failures. If cached features lack fast motion, fingerspelling or facial detail, separately test the last vision block or merger using live vision or earlier features. Preserve the original cache. Vision changes require a separate parameter estimate and matching export.

### How to run and judge a stage

- **Establish a control.** Record the parent checkpoint, the targeted failure, the measurement and acceptable trade-offs before training. Start with a matched, disposable pilot of about 200 updates using the same training draws, seed, effective batch and validation panel. This is a proposed feasibility check. A short pilot cannot establish a quality gain.
- **Isolate the cause.** Keep objectives fixed when comparing layers. Test changes to supervision separately, such as verified same-topic contrasts that differ in action, quantity or negation, or order-sensitive action spans presented in the wrong sequence. Use only training clips for gradients. A reversal of merged feature blocks cannot test motion inside each frame pair.
- **Start a new optimization run.** Restore the parent weights before changing the trainable mask. Verify frozen weights and initial output parity. Give the selected parameters a fresh optimizer, learning-rate schedule and stopping counter. Choose the rate and update budget from the pilot. The original schedule reaches zero at step 18,000. Reuse its optimizer state only for recovery within that original run.
- **Protect recovery.** Keep independent journals, CSVs, checkpoint directories and exact parent hashes. Save all learned modules, including inherited frozen adapters. Verify trainable names, gradients, memory and save/reload behavior before scaling. Within a stage, resume from its last fully validated epoch with its own optimizer, scheduler, sampler and RNG state. Discard any incomplete epoch after interruption or OOM. A failed experiment leaves its parent intact.
- **Promote on evidence.** Run full validation after every candidate epoch with unchanged greedy decoding, 128-token limit and MTP off. Compare the candidate against both its parent and V2 Base on the same 1,962 clips. Report chrF, BLEU-4, BLEURT, repetitions, cap hits and meaning errors by domain. Review swapped, blank and reordered inputs alongside natural examples and blinded ASL review. Check isolated signs, text and general video retention. Require a repeatable improvement on the intended failure within the agreed regression limits. Keep the parent if results are ambiguous or worse.

Evaluate a signed question in **Transcribe** and **Respond** modes separately. Compare the response with the same model answering the verified English question using identical history. Consider additional conversational instruction tuning only if the comparison warrants it. Apply the [deployment budget](V2_ARCHITECTURE.md#inference-memory) to the final accepted model.


## Same-epoch review and decision rule

**Epoch 6 decision.** Epoch 6 completed validation at step 6,000 and paused before Translation. Both bundles passed integrity checks. After the CPU comparison and review of paired translations, epoch 7 resumed from corrected epoch 6. The only training change added word-level detection to the existing repetition penalty. See `runs/evaluation/cpu_review/REVIEW.md` and `epoch6_comparison.json` in the same folder.

Use the same 1,962 validation clips, ordinary greedy decoder, 128-token ceiling, compact vocabulary and original equal-domain scoring. Keep the scheduled 16,000 draws, batch of 16, seed 42 and learning-rate curve fixed across comparisons. Check source quotas, ordered target counts, attempt numbers, phase, optimizer step and manifest hashes before attributing a difference to a change. Use the original branch through epoch 8, and explicitly label any comparison with the historical alignment branch at later epochs. A shared prefix such as epoch 3 is a reproducibility check.

| Epoch | Original → corrected chrF | BLEU | BLEURT | Validation loss | Hit limit |
|---|---:|---:|---:|---:|---:|
| 4 | 15.952 → 16.607 | 0.850 → 1.100 | 0.3123 → 0.3166 | 2.8860 → 2.8879 | 251 → 134 |
| 5 | 17.058 → 16.787 | 1.211 → 1.228 | 0.3149 → 0.3104 | 2.8763 → 2.8800 | 243 → 236 |
| 6 | 17.063 → 16.737 | 1.315 → 1.357 | 0.31916 → 0.31943 | 2.8701 → 2.8720 | 166 → 240 |

The primary metric is still macro chrF. Inspect both domains, BLEURT and token-weighted loss alongside it. Keep cap hits separate from detected loops. For original 4 and 5 only saved aggregate metrics, per-clip BLEURT and logs are available. Cross-epoch bests, guard-only results, training pair wins and teacher-forced losses cannot substitute for matched generated translations. Report uncertainty by resampling source videos within each dataset. Treat the intervals as exploratory.

**Decision at 6.** The proposed fallback required lower chrF and BLEURT plus a worse supporting measure. BLEURT edged up by 0.00026. The intervals for both overall differences include zero. Long How2Sign BLEURT fell by 0.01111, and total loops rose from 317 to 332. Both runs gave generic, off-topic answers. Keep the existing lineage to isolate one detector change. This does not establish that corrected epoch 6 is superior. Original epoch 6 remains available under `preserved_weight/before_epoch3_restart/original`, with a separate backup of corrected 6 under `preserved_weight/epoch6_review/corrected`.

**Translation check.** Keep 10% history dropout, one opportunity per 16 updates, 64 generated tokens, at most eight penalties, unchanged video alignment, ordinary greedy validation and phase-local patience of five. Preserve the existing five-token triggers. Add endings of four-word phrases that occur three times only when the generated token offsets are recoverable. Protect stops and reference continuations. Inspect `word_loops.csv` alongside `grounding.csv`. Compare the completed epoch 7 with original 7 on matching clips and inspect long-clip meaning, new and resolved loops, cap hits, and response diversity. The comparison spans different Foundation histories and cannot isolate the new detector's causal effect.

**Evidence for the detector.** On saved epoch 6 translations the combined rule flagged 270 of 271 long How2Sign loops within the first 64 tokens, versus 263 with the original rule. The same one of 308 other long answers was flagged by both. All 78 repeated references among 100,739 training sentences were protected. Four CPU training probes produced no loops and no penalties under either rule. This establishes detector coverage only. Wait for matched validation before drawing quality conclusions.

Grounding and repetition require separate checks. Test 5% versus 10% history dropout only on the corrected branch. A return to the original checkpoint starts from its own 0% history dropout baseline. Measure real versus swapped and reversed video loss, action and object errors, EOS behavior and translation metrics. In a separate experiment, test half the scheduled learning rate for both visual residual blocks if their output continues to grow without a gain in clip discrimination. Keep the LoRA rank, visual encoder, cache, context, source quotas and negative count fixed. Use a short, disposable train-only pilot from a fixed parent and compare the same held-out panel and step in each arm. Promote a single candidate only after a matched full validation. Do not accumulate unrelated changes in one restart.

The sections below document earlier runs and their original decisions.

## Implementation status

- The [local tokenizer bundle](train_vocab.py) has 147,456 rows, including 243 reserved rows. [CPU verification](verify_train_inputs.py) matched 2,086,906 target tokens over 240,723 training examples after reversing the map. All three task instructions matched. All 427 expected decoder and output tensor headers matched the original model. The [weight check](verify_vocab_weights.py) compared all 1,207,959,552 retained BF16 values in both untied matrices against their source rows in bounded CPU chunks. All matched bit for bit. The original weights remain intact.
- The [joint model](train_model.py) uses 960-channel spatial and temporal bottlenecks with 15,758,464 parameters combined. The pilot follows the [measured memory configuration](CAPACITY.md) with NF4 feed-forward layers, BF16 attention and a frozen input embedding table on CUDA in the accelerated profile. The original reference profile keeps this table on the CPU. Query and value adapters cover all eight full-attention layers. The compact model gathers both untied tables in the audited order at load time.
- The [pilot](train_pilot.py) uses seed 42 and four readers by default. Its training draw has 1,024 How2Sign clips stratified by frame count, 8 OpenASL, 6 Citizen, 4 WLASL, 2 MS-ASL and 4 Alphabet examples. The validation draw uses 16 examples from each existing sentence validation manifest, stratified within source. Frame count approximates duration. The pilot reads the selected validation embeddings from the E: cache into RAM. The full validation sets remain available. No test rows are selected.
- The [launcher](train_launch.py) supports the [pilot](README.md#one-epoch-pilot) and [full run](README.md#full-training) separately. The regression suite passed 58 tests, including injected failures, deterministic resampling, validation rollback and early stopping.
- The [tiny training check](verify_tiny.py) passed after 30 updates. On the 16 training examples, mean per-clip loss fell from 4.5945 to 0.0325. The corresponding loss with deliberately swapped inputs was 4.9310. All 16 correct pairings had lower loss, 15 answers matched exactly and all 16 generated token sequences matched after reloading. All three trainable groups changed. The check discarded its updates. Memorization and input dependence cannot establish semantic translation quality.

### Pilot checks on 17 December

The [model structure check](verify_train_inputs.py) used shapes without allocating model weights. It found 7,882,112 spatial parameters, 7,876,352 temporal parameters and 1,114,112 LoRA parameters across 16 projections. The planned total is **16,872,576 trainable parameters**. Confirm live gradients separately. At initialization the LoRA B matrices are zero, so the first backward pass can have zero A gradients.

The [input check](verify_pilot_inputs.py) passed twice on the full fixed pilot selection with identical results. The [processor comparison](verify_pilot_parity.py) replayed 32 training examples across all six sources. Source hashes, sampled indices and presentation timestamps matched the cache. Native image and video patch values, grids, prompt IDs after reversing the map and multimodal positions matched the pilot on CPU. This included all four stills. The comparison preserves decoded presentation times instead of estimating them from nominal FPS.

| Pilot set | Clips | 95th percentile sequence length | Longest sequence |
|---|---:|---:|---:|
| Training | 1,048 | 988 | 1,053 |
| Validation | 32 | 990 | 996 |

Use zero-based row 30,409 of `sentences_train.jsonl` for the long memory probe. Its 950-token prompt includes 784 visual tokens, followed by 103 supervised tokens including EOS. The [GPU comparison](verify_pilot_logits.py) is a separate inference-only check. It compares fresh native vision with cached BF16 inputs using the same compact decoder. Review its target-position logits before any optimizer work. Generation aborts on nonfinite logits. The retry relies on actual allocation failures for memory recovery.

The [reader benchmark](benchmark_pilot_readers.py) used the same 256 training examples in each pass with the OS file cache warmed. Each result is the median of three passes with randomized worker order while test extraction ran on a separate drive.

| Readers | 4 | 8 | 12 | 16 | 20 |
|---|---:|---:|---:|---:|---:|
| Clips/s | 273.41 | 450.20 | 492.28 | 477.72 | 438.90 |

Keep four readers for the initial GPU measurement. Compare 12 first if data loading delays computation. These rates measure host reads and tensor checks. Cold disk access and GPU training throughput remain unmeasured.

### GPU preflight on 17 December

The RTX 4070 Ti SUPER ran the [native comparison](verify_pilot_logits.py) and [batch replay and isolation controls](verify_gpu_replay.py) on 32 training fixtures from all six sources. The compact decoder ran in evaluation mode with the spatial and temporal blocks bypassed for the comparison. Both paths received the same ground-truth prefix at each of 371 target positions including EOS. These results measure reproducibility. See the [separate validation comparison](V2_EVALUATION.md#saved-comparison) for translation scores before fine-tuning.

| Comparison | Observation |
|---|---|
| Native single-clip vision versus saved features | Strict equality failed for all 32 clips. The top token differed at 11 of 371 positions. |
| Original four-clip groups versus saved features | All 32 BF16 tensors matched bit for bit. All target logits matched. |
| CPU versus GPU preprocessing and native versus optimized attention at fixed shape | All 32 matched in each control. |
| Blank neighboring clips with original lengths | All 32 still matched, including when the selected clip was moved to the first slot. |
| Three blank neighbors of the same length as the selected clip | 30 of 32 matched. Equal batch count alone does not guarantee equality. |

Keep the existing cache. Compare checkpoints under the same vision batching policy. Include single-clip and mixed-duration inference in deployment validation. These results isolate a batch-shape effect on this hardware. They do not identify the exact kernel or establish a translation quality impact.

With both ASL blocks enabled, the 1,053-token fixture produced finite scores at 103 target positions and generated eight tokens from the prompt alone. No gradients, optimizer updates, test scoring or checkpoint changes occurred. PyTorch reserved up to 7.88 GiB. Device-wide usage including the desktop peaked at 9.45 GiB in the samples, leaving at least 6.54 GiB VRAM and 42.29 GiB host RAM. The vision tower was released before decoder loading. This run cannot certify training memory or the 8 GB deployment target. This initial run used the original PyTorch kernels for causal convolution and gated delta operations.

### CUDA forward benchmarks on 17 December

[Benchmark commands](README.md#optional-cuda-acceleration-for-the-decoder) · [Kernel profiles](qwen_runtime.py) · [Preloader](pilot_preload.py)

The RTX 4070 Ti SUPER ran the pruned 147,456-row Qwen decoder with both residual modules and rank-8 LoRA enabled. Every comparison used the same initial adapters, frozen training features and target masks. No backward pass, optimizer or test split was involved.

| Workload | Reference | Accelerated | Throughput gain |
|---|---:|---:|---:|
| 32 training clips with all parameters and inputs on CUDA, median of three timed rounds | 4.52 clips/s | 6.16 clips/s | 36.3% |
| First 128 clips in the actual pilot order including reads, preparation, target scoring and GPU transfer | 3.11 clips/s | 4.48 clips/s | 44.1% |

The sampler run took 41.20 and 28.59 seconds respectively after warmup. The order and weight hashes matched. The eight pilot windows included 123 How2Sign examples, two OpenASL and one each from Citizen, WLASL and MS-ASL. There were 124 single-clip batches and two pairs. Both paths used GPU input lookup. The accelerated path used Triton via Flash Linear Attention for gated delta operations and causal convolution, plus one batch of lookahead. Mean target loss was 3.70738 versus 3.70705. The top-ranked token changed at 48 of 2,811 positions. The 32-clip comparison changed 15 of 371. These are numerical differences on training inputs, with no estimate of translation quality.

The exploratory 32-clip sweep measured 6.02 clips/s with GPU lookup and four readers, 6.05 with 12 readers, 6.21 with pairs and 6.23 with groups of four. Keep four readers, one pinned batch ahead and the existing adaptive microbatches for the pilot. Wider batches changed outputs and need backward memory measurements. Across the timed comparisons, sampled free memory never fell below 4.94 GiB VRAM or 43.0 GiB system RAM. Compilation can take tens of seconds on first use.

The workload includes cached visual inputs. The [custom inference engine](V2_ARCHITECTURE.md#custom-inference-engine-and-comparison-runtime) has yet to be built. A llama.cpp comparison is an option after model adaptation. The forward timings above exclude MTP, live video encoding and optimizer updates.

### Full update and generation checks

On 17 December 2026 the [CUDA benchmark](benchmark_update.py) used the same [update function](pilot_step.py) as the trainer. The first shuffled window contained 16 examples with 373 supervised tokens. Each trial began from the same adapter weights and CUDA random state. Timings include reads, preparation, forward, backward, token normalization, clipping, AdamW and scheduler. They exclude loading, compilation, verification and restoration. The first cold accelerated pass took 79.96 s including compilation.

| Warm configuration | Seconds per update | Clips/s | Peak CUDA allocation, GiB |
|---|---:|---:|---:|
| Reference kernels, CUDA lookup | 18.17 | 0.88 | 9.55 |
| Fused kernels, CUDA preload | 10.82 | 1.48 | 9.27 |
| Same with fused AdamW and multi-tensor division | 10.84 | 1.48 | 9.27 |
| Keep four layers of activations | 10.63 | 1.51 | 9.97 |
| **Keep eight, selected** | **10.34** | **1.55** | **10.67** |
| Keep twelve | 10.06 | 1.59 | 11.36 |

The eight-layer configuration increased throughput by 75.8% over the reference in this window. Twelve saved another 0.27 s but left as little as 2.86 GiB free in monitoring. Use eight with sufficient headroom, otherwise recompute all layers. Keep ordinary AdamW. Loss was 3.83336 with the reference kernels and 3.83514 with the accelerated kernels across all retention settings. All three trainable groups received finite nonzero gradients and changed. Frozen parameters received no gradients. Learning quality still requires a separate evaluation.

The second 16-clip window covered all six media sources and the longest 1,053-token pilot input. In this earlier benchmark the planner counted up to 1.75 GiB of reusable allocator memory when physical headroom was at least 3.1 GiB. The old reserve checks used physical availability. With identical microbatches, keeping eight layers reduced 6.67 s to 6.27 and 6.26 s on repeat, with the same loss. Minimum sampled free VRAM was 3.41 GiB during this run. The fallback with CPU embedding lookup, single clips, full recomputation and no upload prefetch took 7.59 s and allocated 8.12 GiB at peak. Its grouping changed the loss slightly. The GPU still ran the decoder and backward pass. All observed host memory samples exceeded 41 GiB free.

The [generation benchmark](benchmark_mtp.py) compared prompt-only results on 16 How2Sign and 16 OpenASL validation clips with a 128-token limit. One warmup was excluded. Each method used the same compact model and initial adapters.

| Mode | Seconds | Output tokens | Exact matches to greedy | Drafts accepted |
|---|---:|---:|---:|---:|
| Greedy | 45.45 | 978 | 32/32 | — |
| Paired MTP verification | 35.63 | 1,024 | 27/32 | 485/552 |
| Serial MTP verification | 50.06 | 978 | 32/32 | 855/974 |

Paired verification changed five outputs even after switching the cached verification step to the single-token recurrence. The affected examples varied between implementations. The cause remains unresolved. Different output lengths preclude a matched-output speed claim. Use greedy decoding for comparable validation scores and repeat MTP measurements after adaptation. No test data, checkpoint publication or pilot training was involved.

### Interruption and rollback

The [epoch store](epochs.py) flushes and hashes a complete bundle, publishes the file with a write-through rename on Windows, then commits the epoch and its validation record in one SQLite transaction. On restart it checks signatures and SHA-256, falls back past a damaged bundle and removes unfinished or unregistered trainer files. Only a validated epoch can advance the run. A pilot interrupted anywhere before that commit restarts from seed 42.



### Loader change after validated epoch 10

On 21 December 2026 the first attempt at epoch 11 was stopped after update 10,464. The [continuation](train_full.py) restores the complete validated epoch 10 bundle at step 10,000. The source snapshot, settings, previous journal and parent record live under `runs/full/loader64/` locally. Keep that directory with the run. Use attempt numbers when comparing the replayed steps in the CSV logs.

The old worker retained roughly two additional OS threads per optimizer update. The [shared loader](train_data.py) now reuses four readers for training and validation and [one upload worker](pilot_preload.py) for the life of the trainer. It queues up to 64 ordered raw feature clips on the CPU, about 392 MiB at the largest grid before overhead. Only one pinned microbatch can be staged ahead on CUDA. Each 16-clip optimizer window still owns its contrastive pairs, history masks and repetition probe. Sample order, losses, validation, stopping rules and the original learning-rate curve are unchanged.

The worker context in [train_pilot.py](train_pilot.py) supplies these pools to both supervised training paths. Call the loader from that context on the sampler thread. [Regression checks](test_training_io.py) cover reuse, bounded queues, order, early exit and error cleanup. For live verification compare worker thread counts over multiple updates and compare rates on identical step ranges after warmup.

Attempt 2 stopped at step 10,046. Its settings, source and journal snapshot are under `runs/full/loader64/attempt2/`. Attempt 3 restored the same validated step 10,000. The LoRA trainer logs the wait to collect each ordered window and the subsequent update in `runs/full/loader.csv`. The two durations exclude logging. The wait measures time blocked on the CPU inputs, not GPU idle time. During validation the loss pass reuses the prompt's frozen video tensor. It builds target IDs, labels, positions and masks separately after generation. The old and new paths produced identical CUDA inputs for 32 validation clips across both datasets.

### Pairing fix after validated epoch 12

On 21 December 2026 both initial epoch 13 attempts failed at update 12,044. The OpenASL draw crossed a shuffle boundary and training row 32,167 appeared in positions 1 and 16 of the same window. The old index lookup applied three comparisons when only two were selected. Replay matched the logged counts for all 9,043 previous updates with pairing enabled.

[Alignment](video_alignment.py) now tracks the specific clip selected in each window. Both occurrences still contribute their translation targets. Only the first selected occurrence receives the extra comparison. The count check stays active. The [regression test](test_video_alignment.py) covers repeated draws, swapped occurrence order and a different task with the same index.

Attempt 3 restored the validated epoch 12 parent at step 12,000 with its optimizer, sampler, random states and original 18,000-step schedule. Keep the archived sources, settings, parent record and pre-change journal under `runs/full/pairing12/`. The [validation scorer](epoch_bleurt.py) follows that record for the earlier checkpoints.

The live worker completed step 12,044 at 14:32:20 IST with 16 draws, one comparison per dataset and zero replay error. The logged rates matched both earlier attempts through 12,043 and the original cosine schedule through 12,046.

### Matched epoch 10 review

The preserved alignment branch and corrected branch each reached step 10,000 with 16,000 draws and 264,923 target tokens that epoch. Both returned text for every one of the same 1,962 validation clips. The local comparison uses the original, unedited outputs and checkpoint-linked BLEURT scores. The historical alignment branch used eight resident blocks and the corrected run used 16. Their learning rates and decoding settings matched.

| Validation measure | Preserved 10 | Corrected 10 | Corrected 9 |
|---|---:|---:|---:|
| Macro chrF | 17.003 | 17.285 | 17.425 |
| Macro BLEU | 1.252 | 1.125 | 1.315 |
| Macro BLEURT | 0.31819 | 0.31566 | 0.31567 |
| Hit 128 tokens | 238 | 193 | 125 |
| Four-word phrase repeated at least three times | 341 | 339 | 275 |
| Returned text below the limit with no detected loop | 1,617 | 1,623 | 1,681 |
| Distinct output strings | 1,118 | 1,057 | 1,182 |
| Closer to own reference than a similar-duration same-source reference, out of 1,875 | 994 | 1,014 | 1,013 |

The correction reduced limit hits by 2.29 percentage points at epoch 10. The exploratory 95% interval from 5,000 paired resamples of source videos within each dataset was −3.81 to −0.76 points. The net gain in replies below the limit without a detected loop was 0.31 points (−1.25 to +1.83). These checks cannot establish correct meaning. The intervals for the three overall translation metrics and same-source preference each included zero. How2Sign drove the chrF gain. OpenASL chrF fell from 16.485 to 16.307. Keep corrected epoch 9 as the current primary-metric leader. Continue the existing schedule from validated epoch 10.

Across 340 matched validation intervals with identical clips, output strings and token counts, median elapsed time rose from 0.97 to 1.46 seconds. These intervals include loss scoring. They exclude the extra grounding trials, startup, completion and regular metric refreshes. Median system CPU use across validation was 10.1% and 92.1% respectively. A controlled inference comparison is still needed to attribute the timing difference.

## Operating contract

- During V2 training, size microbatches using clip cost, free VRAM and reusable allocator memory. Prefetch uses actual available space. The trainer has no fixed desktop reserve or PyTorch allocator cap. A real allocation failure discards the uncommitted epoch and allows one reduced-memory retry from the latest validated checkpoint. Desktop use can contend with training.
- Use native Windows, [V2 launcher](v2.ps1), project-local model files and shared inputs in `E:\Sign2Speech\dataset`. Read prepared clips and selection files from `E:\Sign2Speech\dataset\V2.0`. Store training features under `G:\sign2speech\dataset\V2.0` and separate validation and test features under `E:\Sign2Speech\dataset\V2.0\features`. Keep test references sealed until final scoring. Measure reads from G separately from source ingestion on E. Run a single GPU worker. No training until separately requested.
- The first cache uses frozen BF16 merged features only, before the two trainable modules. Use source hash, processor and model revision, sample timestamps, grid, split and policy to verify parity. It uses 224-square letterboxing, up to 32 timeline samples per sentence and 16 per word, duplicated stills for the image grid. Recheck actual template, timestamp and still-image parity before training. Compare 64 samples on fast motion separately. Direct decode remains available for augmentation. Do not treat cache completion as training approval.

## Multi-task curriculum

Use the same model and both new modules from step one. Keep the task prompt distinct for static handshapes, isolated signs and translation. Keep dataset-only alphabet commands separate. Do not infer dynamic J/Z recognition from stills. Normalize ambiguous glosses against the shared mapping and ASL-LEX metadata. Never train on diagnostics or test rows. Source counts and overlap are in [selection](SELECTION.md).

| Training source | Rows | Foundation | Translation | Refinement |
|---|---:|---:|---:|---:|
| ASL Alphabet | 87,000 | 10% | 3% | 1% |
| ASL Citizen | 40,154 | 25% | 12% | 5% |
| WLASL | 11,938 | 10% | 5% | 3% |
| MS-ASL | 892 | 2% | 1% | 1% |
| How2Sign | 31,046 | 30% | 34% | 35% |
| OpenASL | 69,693 | 23% | 45% | 55% |

The [full sampler](full_data.py) uses these draw ratios for six foundation epochs, eight translation epochs and four refinement epochs, subject to early stopping. Each epoch has 16,000 draws. The sampler shuffles each source before repeating it and continues from its absolute draw offset on recovery. Each checkpoint records draws, unique examples, repeats and cumulative coverage per source. A complete schedule makes 288,000 draws covering 167,803 distinct examples, including all 153,723 videos and 14,080 alphabet stills. Early stopping may reduce coverage. Evaluate isolated recognition separately and track the 113 shared WLASL signers.

## 0. Vocabulary and interface gates

- Use the [training-only vocabulary audit](VOCABULARY.md) and locally generated 147,456-row map. Freeze this selection before evaluation. The 131,072-row variant is a contingency. Keep the full-vocabulary model as the reference.
- Derive the reverse map with explicit missing entries. Gather identical original rows in both untied embedding and output matrices before training. Preserve ordered BPE dependencies and remap every special ID in tokenizer, processor, model, generation settings, stop lists, suppressed IDs, template and runtime metadata. Keep reserved rows inaccessible as text. Generate labels anew. Never substitute a missing ID or reuse V1 class indices.
- Check parity across Python and export runtimes for special markers, chat templates, timestamps, video placeholders, tools, reasoning, generation controls and Unicode. Compare retained row logits before softmax on matched inputs. Verify omitted logits cannot be sampled. Test names, accents, mixed-language turns, code, numbers, negation, long history and reasoning quality against the original before scaling. Check both token inflation and semantic change. If unacceptable, restore necessary rows using training-only information or revert to full vocabulary before extended training.
- Package the maps, tokenizer, processor, joint modules and configs with each checkpoint. Confirm save, reload, resume and export with both simultaneous and individual sessions. Never remap a second time.

## 1. Establish the reference and resource envelope

- Use the existing V2 Windows environment. Record runtime versions, checkpoint revision, processor, split hashes, seed and memory before any job. The workstation reported 16,376 MiB total and 8,076 MiB free at inspection. Recheck on an idle GPU. A successful inference load alone cannot establish training feasibility.
- Prove the intended inference engine accepts this Base architecture, native video positions, temporal metadata, Q8 visual component, both decoder formats and the custom modules. Compare processor IDs, grid, timing and output with a reference fixture. Check memory on a short and a representative long input before committing to a full run.
- Use the [verified training split](SELECTION.md). Use 32 mixed fixtures (4 Alphabet, 6 Citizen, 4 WLASL, 2 MS-ASL, 8 How2Sign, 8 OpenASL). Check the video pairs manually for alignment, handedness and caption leakage. Record a frozen model baseline on a fixed validation sample. Verify the exact video template and prompt, teacher-forcing shift, padding, EOS and loss mask. Score only English target tokens and EOS. Never pass the reference at generation time.
- Profile 16, 32 and 64 sampled frames as separate cost buckets at a representative 224-pixel square grid, preserving aspect ratio in real clips. Measure native token counts, timestamp markers and output length. Compare temporal density against resolution on matched examples. Retain complete sentences and report coverage by duration. Do not allocate a large feature cache before measuring it.

## 2. Fit one local optimizer step

- Proposed starting point is [QLoRA](https://huggingface.co/docs/peft/en/developer_guides/quantization) with NF4 frozen language linear weights, double quantization and BF16 compute where supported. Keep native vision and merger frozen. Attach the proposed 16M combined residual spatial fusion and temporal blocks after the merger. Optimize both alongside LoRA from the first update. Check gradient paths and parameter changes in all three groups. Confirm quantization skips incompatible hybrid operators. Inspect actual module names and trainable counts. Apply rank 8, alpha 16, dropout 0.05 LoRA to language full-attention query and value projections first. This deliberately covers only the full-attention layers. Expand coverage in a controlled comparison if needed.
- Start the memory probe at microbatch one, then bucket by video token cost and vary microbatch size with accumulation adjusted toward 16 examples per update. Use gradient checkpointing, disable the generation cache during training and start with learning rate 1e-4, AdamW, cosine decay, 5% warmup and gradient norm cap 1.0. These are pilot defaults. Use a fixed seed and matched updates for comparisons. GGUF formats are deployment exports.
- Measure peak memory through backward, first optimizer update, second update, generation and save/reload. Confirm only intended parameters change and the loss is finite. Cache only frozen features upstream of both custom blocks offline only if the frozen path gives equivalent logits, preserving timestamps, masks, positions and grid. Key by sample, temporal selection, processor and weight revision. Release the visual tower during cached training. Invalidate features if any upstream component changes. If memory remains tight, reduce token cost and recheck coverage before increasing workload.
- Memorize the tiny fixture and verify resume and deterministic generation. Stop on misalignment, silent truncation, shared-memory spill or reload failure.

## 3. One-epoch decision point

Follow the [evaluation plan](V2_EVALUATION.md) for the step-zero baseline, language retention checks and general video benchmarks. Keep the pilot validation prompts and the checkpoint selection rule fixed.

- Use a fixed duration-stratified 1,024-pair How2Sign training subset plus small fixed coverage batches for the other five media sources. Benchmark CPU workers 4/8/12/16/20 within resource limits, direct versus cached input, token buckets, prefetch, attention and microbatch choices. Run **one epoch only**, with visible training and validation, CSV metrics, clips/s, target tokens/s, peak VRAM, host RAM and projected full-run time. Stop for review before scaling. A short pilot establishes throughput and correctness. It cannot establish final quality.
- Generate on fixed held-out examples with correct video, blank video, swapped video and reordered frames. Keep timing and prompt comparable. Track corpus chrF, BLEU, empty responses, hallucinations and meaning errors in negation, names, quantities and fingerspelling. Compare against frozen outputs and check that predictions depend on the actual clip. Inspect failure cases with ASL reviewers.
- Evaluate residual blocks enabled and bypassed on the same checkpoint. If motion errors persist, compare denser temporal sampling. Inspect failures before changing architecture. Keep the blocks in the first joint run.
- Test simultaneous independent videos at variable batch sizes starting with 1, 2 and 4. Check session isolation, retained conversation history, reasoning and tool markers, ordering, p50/p95 latency, host memory, GPU peak and throughput. Keep 262,144 configured by default and exercise 65,536, 131,072 and native-length sessions progressively with explicit cache offload where needed. Record unsupported combinations and compare concurrent versus serial latency. The short training pilot cannot demonstrate long-session quality.

### Pilot result on 17 December 2026

The [independent review](review_pilot.py) verified the committed checkpoint digest, all three trainable groups, the optimizer slots, the scheduler position and both validation sources. A single epoch covered 1,048 clips and 22,132 supervised tokens in 66 updates. Training took 687.84 seconds at 1.52 clips/s and validation took 75.04 seconds. Peak PyTorch reservation was 11.19 GiB. The local comparison is in `runs/train/pilot_vs_D.csv`.

| Fixed 32-clip panel | D before training | Pilot epoch 1 |
|---|---:|---:|
| Mean chrF | 9.086 | 16.868 |
| How2Sign chrF | 6.826 | 17.814 |
| OpenASL chrF | 11.346 | 15.923 |
| Mean BLEU-4 | 0.325 | 0.589 |
| Target loss | 3.6913 | 3.1889 |
| Generation limit hits | 4 | 3 |

There were 23 distinct translations across 32 clips. Several unrelated clips produced the same generic instructional phrases. The pilot was heavily weighted toward How2Sign. Treat this as an operational pass and a warning about repetition. Check whether gains hold on the full validation split and whether changing the video changes the meaning. The full run starts independently from D with a new optimizer and the six-source curriculum.

## 4. After pilot review

Use 31,046 How2Sign and 69,693 OpenASL training pairs. Compare How2Sign-only and mixed runs under matched budgets. Report the 1,739 How2Sign and 223 OpenASL validation rows separately. Select the overall checkpoint by equal-domain mean chrF and review translation meaning separately. Each phase starts with a fresh chrF baseline and patience of five validations. Exhausting patience advances the curriculum. Refinement always reaches its four-epoch limit under this setting. Earlier transitions shorten the run while retaining the original 18,000-step cosine decay schedule and 900-step warmup. Preserve the optimizer, sampler, random state and source draw offsets across phases. Reserve all 3,286 test examples until configuration and export selection are frozen.

After the staged experiments, export from a copy of the last accepted model. Keep V2 Base intact. Merge supported decoder LoRA updates once into the matching high-precision weights with the same reduced row order before quantization. Ship both trained residual modules and verify their execution with the matching processor. Use representative training-only calibration for IQ3_M, including video-conditioned examples where supported. Verify any visual changes are in the matching visual export. Compare reference, Q4_K_M and IQ3_M on identical validation clips. Agree allowable translation loss and latency before export selection. Require the full GPU peak below 8,000,000,000 bytes. Test the chosen export once on the sealed split.

## Translation retry from epoch 7

The retry restores step 7,000 including both visual modules, LoRA, optimizer, scheduler, sampler and random states. Translation resumes at 0/5 with a phase best of 16.9789 chrF. Epoch 3 remains the global chrF leader at 17.1111. Epoch 7 had the highest BLEU and fewer repetitive translations than epochs 6 and 8. Its BLEURT difference from epoch 6 is too small to establish superiority.

| Original epoch | chrF | BLEU | BLEURT | Repeated | Hit 128 tokens | Same-source wins |
|---|---:|---:|---:|---:|---:|---:|
| 6 | 17.0626 | 1.3152 | 0.31916 | 317 | 166 | 1,012 |
| 7 | 16.9789 | 1.3550 | 0.31878 | 224 | 135 | 1,000 |
| 8 | 16.7789 | 1.2319 | 0.31726 | 308 | 234 | 1,044 |

Of 1,962 outputs, count a translation as repetitive if a four-word sequence occurs at least three times after lowercasing and splitting on whitespace. Only one reference meets that definition. For 1,875 clips with a distinct alternative, compare sentence chrF against the correct reference and the reference of a different clip from the same source with the closest frame count. Count a win only for a strictly higher score on the correct one. Report each dataset separately. This diagnostic measures overlap and can miss factual errors.

In a separate GPU check, 31 of the fixed 32 validation examples had a compatible different-source video from the same dataset. All 31 clean generations matched epoch 7 exactly. The correct video yielded lower reference loss than the swap on 25 clips. Mean losses were 2.802 with the original, 3.030 with the swap, 2.806 after reversing the order of merged frame pairs and 3.119 with zero visual features. Reversing the feature order preserves within-pair information. This small check cannot establish motion understanding. See the local report `runs/evaluation/epoch7_video_controls.json`.

The retry tests whether reducing the English cues available during training improves reliance on the video. Independently hide each preceding answer embedding with probability 0.10 on training sentences only. Keep the complete video, prompt, positions, labels, EOS and all isolated-sign and alphabet examples. Use the same validation loss, greedy decoder and 128-token limit. Do not directly compare masked training loss to unmasked training loss.

Compare the new epoch 8 with both original epochs 7 and 8 on all 1,962 validation examples. Check the two domains, repetition, capped generations and same-source wins alongside the official scores. Inspect the fixed 32 translations for changed actions, participants, negation and quantities. Fluent text that describes the wrong action is a translation failure. The test set stays sealed.

## Contrastive alignment from epoch 8

The validated retry reached step 8,000 with chrF 17.0026, BLEU 1.3374 and BLEURT 0.3160 on 1,962 clips. The separate 96-clip frame study found a BLEURT gain for 64 frames but an inconclusive chrF change and more repetitive answers in the longest group. Retain the existing 32-frame BF16 cache. The local report is `runs/evaluation/frames_epoch8/REPORT.md`.

The alignment continuation restores the trainable tensors, AdamW moments, scheduler, sampler and random states. The next optimizer update uses 0.00006315745629207021. The original 18,000-step cosine schedule, one-time 900-step warmup, five-validation phase patience and source quotas remain unchanged. No additional parameters or optimizer steps are needed.

For each 16-example window, [the alignment module](video_alignment.py) selects up to one eligible training sentence per domain in shuffled order. Match a different 32-frame clip from the same source, within 20% of the original frame count. Require distinct IDs and file hashes, at least four unique word tokens per caption and a word-set Jaccard overlap at most 0.25. The closest eligible frame count wins. These are heuristic contrasts. Two differently worded captions can still express similar meanings.

Let P and N be mean target-token losses with the correct video and swapped features respectively. The prompt, timestamp slots, English labels, history mask and LoRA dropout mask match. For a paired example, add `0.10 × 0.20 × softplus((P − N) / 0.20)` to P. Accumulate by the original target-token counts. One extra scoring pass lets the two gradient computations run sequentially within the VRAM budget. Unpaired examples, isolated signs, alphabet, validation and generation retain their existing objectives or behavior.

Inspect `runs/full/alignment.csv` by epoch, attempt and step. A positive mean gap means the correct video better predicts the target than the swapped video. The dashboard still logs positive translation loss. Judge quality by the unchanged held-out metrics and generated examples. Contrastive wins during training alone cannot demonstrate translation improvement.
