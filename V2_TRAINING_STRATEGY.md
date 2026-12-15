# Sign2Speech V2 training strategy

15 December 2026 · CPU pilot integration verified · Training-split feature extraction complete · No training scheduled

[Architecture](V2_ARCHITECTURE.md) · [Selection](SELECTION.md) · [Budget](V2_VRAM_PLANNER.html)

**Pilot objective** — validate a pruned Qwen3.5-9B-Base with native vision, the new spatial and temporal modules and decoder LoRA trained jointly from step one. Retain reasoning, conversation and generation features.

## Implementation status

- The [local tokenizer bundle](train_vocab.py) has 147,456 rows, including 243 reserved rows. [CPU verification](verify_train_inputs.py) matched 2,086,906 target tokens over 240,723 training examples after reversing the map. All three task instructions matched. All 427 expected decoder and output tensor headers matched the original model. Only sampled embedding and output rows have been gathered so far.
- The [joint model](train_model.py) uses 960-channel spatial and temporal bottlenecks with 15,758,464 parameters combined. The pilot follows the [measured memory configuration](CAPACITY.md) with NF4 feed-forward layers, BF16 attention and a frozen input embedding table on the CPU. Query and value adapters cover all eight full-attention layers. The compact model gathers both untied tables in the audited order at load time.
- The [pilot](train_pilot.py) uses seed 42 and four readers by default. Its training draw has 1,024 How2Sign clips stratified by frame count, 8 OpenASL, 6 Citizen, 4 WLASL, 2 MS-ASL and 4 Alphabet examples. The validation draw uses 16 examples from each existing sentence validation manifest, stratified within source. Frame count approximates duration. The validation embeddings stay in RAM only. The full validation sets remain available. No test rows are selected.
- The [launcher and control instructions](README.md#one-epoch-pilot) cover a single epoch. The CPU suite passed 30 tests including prompt masks, controller operations, synthetic recovery and checkpoint payloads. Real feature and logit parity, the frozen baseline, GPU capacity through backward and optimizer updates, live recovery, translation quality and export compatibility remain open. Review those measurements before scaling.

## Operating contract

- Always leave **2.2 GiB VRAM and 20 GiB host RAM** for regular use. Check available memory before allocating, budget for other active programs, and start around 13 GiB peak GPU use or less. Dynamically shrink subsequent batches, prefetch and worker counts under pressure. Pause and release the worker if the floor cannot be respected. Measure live free memory during validation and export as well. A fixed PyTorch allocator cap alone cannot guarantee system-wide reserves.
- Use native Windows, [V2 launcher](v2.ps1), project-local model files and shared inputs in `E:\Sign2Speech\dataset`. Read prepared clips and selection files from `E:\Sign2Speech\dataset\V2.0`. Store frozen features under `G:\sign2speech\dataset\V2.0`. Measure reads from G separately from source ingestion on E. Run a single GPU worker. No training until separately requested.
- The first cache uses frozen BF16 merged features only, before the two trainable modules. Use source hash, processor and model revision, sample timestamps, grid, split and policy to verify parity. It uses 224-square letterboxing, up to 32 timeline samples per sentence and 16 per word, duplicated stills for the image grid. Recheck actual template, timestamp and still-image parity before training. Compare 64 samples on fast motion separately. Direct decode remains available for augmentation. Do not treat cache completion as training approval.
- Use [control.py](control.py) through the [pilot launcher](train_launch.py) for console and chat commands. Pause or release ends the worker and frees its resources. Stop also exits the supervisor. Resume restores committed work. Retry restarts the current unit. Interrupts and restarts go to a durable journal and CSV. [EpochStore](epochs.py) commits only after successful validation. A completed training pass with incomplete validation is an interrupted epoch. Resume from the preceding committed epoch, or the initial seed if none exists. Include both modules, LoRA, scaler when applicable, optimizer, scheduler, RNGs, task sampler, best score, patience, epoch, model and data signatures. Retain best, latest and a previous recovery point. Check recovery with the real trainer before a full run.
- Keep a foreground dashboard with separate train and validation bars, ETA, clips/s, tokens/s, memory, CPU and GPU load. Log training, validation, hardware, throughput, checkpoint and interrupt CSVs. No automatic full run.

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

These are proposed draw ratios. Log unique exposure, repeats and GPU time per task. Define a fixed draw budget after the pilot. Shuffle within each task before repeating, with deterministic restart seeds. Compare to uniform sampling. Use sign-preserving changes only on uncached inputs. Evaluate isolated top-1/top-5 separately and track the 113 shared WLASL signers.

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

- Use a fixed duration-stratified 1,024-pair How2Sign training subset plus small fixed coverage batches for the other five media sources. Benchmark CPU workers 4/8/12/16/20 within resource limits, direct versus cached input, token buckets, prefetch, attention and microbatch choices. Run **one epoch only**, with visible training and validation, CSV metrics, clips/s, target tokens/s, peak VRAM, host RAM and projected full-run time. Stop for review before scaling. A short pilot establishes throughput and correctness. It cannot establish final quality.
- Generate on fixed held-out examples with correct video, blank video, swapped video and reordered frames. Keep timing and prompt comparable. Track corpus chrF, BLEU, empty responses, hallucinations and meaning errors in negation, names, quantities and fingerspelling. Compare against frozen outputs and check that predictions depend on the actual clip. Inspect failure cases with ASL reviewers.
- Evaluate residual blocks enabled and bypassed on the same checkpoint. If motion errors persist, compare denser temporal sampling. Inspect failures before changing architecture. Keep the blocks in the first joint run.
- Test simultaneous independent videos at variable batch sizes starting with 1, 2 and 4. Check session isolation, retained conversation history, reasoning and tool markers, ordering, p50/p95 latency, host memory, GPU peak and throughput. Keep 262,144 configured by default and exercise 65,536, 131,072 and native-length sessions progressively with explicit cache offload where needed. Record unsupported combinations and compare concurrent versus serial latency. The short training pilot cannot demonstrate long-session quality.

## 4. After pilot review

Use 31,046 How2Sign and 69,693 OpenASL training pairs. Compare How2Sign-only and mixed runs under matched budgets. Report the 1,739 How2Sign and 223 OpenASL validation rows separately. Select checkpoints using validation translation quality, with equal-domain mean chrF as a proposed primary metric and meaning checks. Validate each epoch and stop after three consecutive evaluations without improvement as a starting rule. Keep a resumable latest state and a best adapter. Reserve all 3,286 test examples until configuration and export selection are frozen.

Merge decoder LoRA into the matching high-precision base with the same reduced row order before quantization. Ship both trained residual modules and verify their execution with the matching processor. Use representative training-only calibration for IQ3_M, including video-conditioned examples where supported. Verify any visual changes are in the matching visual export. Compare reference, Q4_K_M and IQ3_M on identical validation clips. Agree allowable translation loss and latency before export selection. Require the full GPU peak below 8,000,000,000 bytes. Test the chosen export once on the sealed split.
