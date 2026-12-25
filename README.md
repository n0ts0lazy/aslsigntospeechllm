# ASL Sign to Speech LLM

See [Inference engine and demo tasks](teammate.md) to start development on CPU with synthetic clips.

V2 is a Windows research pipeline for continuous ASL video to English. It covers dataset selection, vocabulary pruning, frozen Qwen3.5-9B-Base feature extraction, a one-epoch pilot and [full training](#full-training). This repository contains source, setup instructions and the [dataset catalogue](dataset_catalogue.csv). Downloaded weights, media, caches, personal run state and generated manifests stay local.

## Project guide

- [Roadmap](V2_ROADMAP.md) · [Architecture](V2_ARCHITECTURE.md) · [V1 lessons](V2_NOTES.md) · [Inference and product engineering](teammate.md)
- [Training strategy](V2_TRAINING_STRATEGY.md) · [Evaluation and benchmarks](V2_EVALUATION.md) · [Vocabulary audit](VOCABULARY.md) · [Maintainer tools](tools/README.md)
- [Capacity study](CAPACITY.md) · [Storage migration](AFTER_MIGRATION.md) · [VRAM planner](V2_VRAM_PLANNER.html) (open the HTML locally)

On 15 December 2026 the local training cache completed all 240,723 examples. A [separate replay](CACHE_INTEGRITY.md) matched 11,040 OpenASL clips bit for bit. On 17 December the [CPU checks](V2_TRAINING_STRATEGY.md#pilot-checks-on-17-december) covered every retained vocabulary row, all 1,080 pilot examples and native preprocessing on 32 training fixtures. The [GPU preflight](V2_TRAINING_STRATEGY.md#gpu-preflight-on-17-december) matched all 32 when replaying their original groups. Single-clip inference showed differences.

The [pre-training comparison](V2_EVALUATION.md#saved-comparison) covers four configurations on eight fixed evaluation panels. Use D as the pilot reference and A to track changes from original weights. On the workstation, results live under `runs/evaluation/` in `BASELINES.md`, `baseline_metrics.csv` and `baseline_manifest.json`.

## Setup

Use PowerShell 7, Git, uv, Python 3.13, FFmpeg on PATH and an NVIDIA GPU with a compatible driver. The environment below pins the Windows CUDA 13.0 wheels.

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match -r requirements-v2.txt
.\v2.ps1 download
.\v2.ps1 python -m unittest discover
```

The downloader resumes partial files and verifies HF blob or LFS content digests against a pinned revision. Each machine needs its own weights and dataset selection. The local model root is `models/original/Qwen3.5-9B-Base`. [Storage paths](storage_paths.py) default to the sibling `dataset` folder. Prepared inputs and selection manifests live under its `V2.0` subdirectory. Set `S2S_DATA` to override the input root and `S2S_FEATURE_CACHE` to override the training feature destination. The validation and test stores follow the prepared dataset directory. See [ingest](INGEST.md) and [selection](SELECTION.md) for the expected raw inputs and manifest order. The catalogue links are metadata only. Keep the shared tree available even when an archive exists.

## Local storage

The default training store is the workstation path `G:/sign2speech/dataset/V2.0`. Set both paths before preparing data. Use absolute paths on volumes with sufficient space. The training feature root must be separate from the validation and test stores. Choose the same environment settings for every shell.

~~~powershell
$env:S2S_DATA = 'D:/dataset'
$env:S2S_FEATURE_CACHE = 'F:/features/V2.0'
~~~

See [optional evaluation environments](ENVIRONMENT.md) for the additional scoring packages. All jobs run in the foreground. Source hashes are part of the checkpoint identity. Build new artifacts from this checkout. Follow [ingest](INGEST.md), then [selection](SELECTION.md) before feature extraction. Historical run branches and their checkpoints are local research records.

## Feature extraction

```powershell
.\v2.ps1 python audit_vocab.py
.\v2.ps1 python feature_cache.py --probe
.\v2.ps1 cache
```

This is inference-only extraction of frozen merged visual embeddings on training rows. The default job skips validation and test. The [held-out writer](validation_cache.py) separates validation and test by manifest, cache signature, directory and progress log. Each verified 32-example shard under `$S2S_FEATURE_CACHE/<signature>` carries IDs, original hashes, grids, frame indices and timestamps. A signature separates versions. The 224-square letterboxed profile samples up to 32 frames per sentence or 16 per isolated sign across the full clip. Stills use a repeated pair. Check tokenizer/processor and logit equivalence before using features for optimization. Budget about 786 GiB for the current BF16 cache plus the 60 GiB reserve and filesystem overhead on the feature drive.

The cache visits datasets in increasing order of estimated BF16 storage. MS-ASL comes first, followed by ASL Alphabet, WLASL, ASL Citizen, How2Sign and OpenASL. The original shard IDs, clip order and four-clip batches stay fixed. A shard spanning two sources runs with the earlier scheduled source and credits each clip to its own dataset.


NVDEC and Radeon D3D11VA each receive a share of eligible 8-bit H.264 clips according to measured service times and backlog. MPEG-4 Part 2 and stills stay on CPU. The first hardware result per dataset and device, then every 128th, is compared with software RGB frames, indices and timestamps. A mismatch uses the CPU result and disables that path for the dataset in this process. Unsupported streams fall back to CPU.

The RTX processes four clips at a time. Each temporal pair attends independently within its 14 × 14 spatial grid. Up to 10 writers flush and verify files concurrently. The encoder releases decoded frames before handing off CPU-resident BF16 tensors and metadata. The queue grows on demand to 64 outstanding shards, including writes in progress and verified files awaiting publication. The encoder waits when the queue fills and drains it when available RAM runs low. Set `S2S_WRITERS` from 1 to 10 and `S2S_WRITE_DEPTH` from 1 to 64 before launch. Run `.\v2.ps1 python test_cache_writer.py` to test parallel writes, ordering, failure handling and disk space checks.


ASL Citizen, How2Sign and OpenASL use separate CUDA streams for transfers while keeping BF16 and the original groups of four. On each launch, the first new single-dataset shard for each of these sources is computed both ways from the same decoded frames. If any feature bit or metadata field differs, the worker uses the original encoder for that source. Mixed shards always use the original path. Set `$env:S2S_STREAMS='0'` before launch to disable overlap. To compare both paths with the cache worker idle, run `.\v2.ps1 python benchmark_streams.py`. The report in `runs/capacity/stream_bench.json` measures encoding with predecoded inputs and excludes disk writes.

### Validation and test features

Run `.2.ps1 validation` after the training cache completes. Reserve `.2.ps1 test` for final evaluation after validation. Test labels must stay outside training and model selection.

| Split | Sentences | Words | Feature root |
|---|---:|---:|---|
| Validation | 1,962 | 13,693 | `E:\Sign2Speech\dataset\V2.0\features\validation` |
| Test | 3,286 | 35,334 | `E:\Sign2Speech\dataset\V2.0\features\test` |

Both stores completed locally on 17 December 2026. The integrity scan checked all 490 validation shards and 1,208 test shards against the manifests, including tensor dimensions, timestamps and all BF16 values for finiteness. The evaluation reader loaded a sample of each task and split with video decoding disabled. These were storage checks only. No test predictions were scored.

Each root contains a signature directory with separate `sentences` and `words` folders. Frozen extraction uses only source fields. Cache files contain no reference captions or label targets. The 28 repeated alphabet diagnostics are outside both splits. Budget up to 180 GiB total for the two stores, leaving 60 GiB free on the active drive.


The pilot requires a matching completion marker when a validation plan exists. For final inference, `train_data.iter_evaluation_features(training_root, "test", "sentences")` streams verified inputs in original order. Supply `"words"` for isolated signs. Here `training_root` is the signature directory under the training feature root. Use `with_target=False` for generation. Score references separately after configuration selection. Cached measurements exclude decoding and vision encoding time. Use source clips to measure end-to-end latency.

## Offline trainer checks

After the training-only vocabulary audit, run these commands from the V2 directory. None starts caching or training.

```powershell
.\v2.ps1 python train_vocab.py
.\v2.ps1 python verify_train_inputs.py
.\v2.ps1 python -m unittest discover
```

[Vocabulary preparation](train_vocab.py) writes the reversible maps, tokenizer, chat template, processor and configs to the ignored `models/vocab-147456` folder. The 147,456 rows include 243 reserved slots excluded from generation. [Input checks](verify_train_inputs.py) compare all training targets with the original tokenizer and check the decoder and head tensor headers. The loader gathers the selected embedding and output rows separately at launch. The original checkpoint stays intact.

### Checks with the completed training and validation caches

These CPU commands can run while the separate test cache is being written. They read training or validation inputs only. The local reports under `runs/preflight` contain measurements, with no saved feature copies.

| Command | What it checks |
|---|---|
| `.\v2.ps1 python verify_vocab_weights.py` | Compares every retained BF16 input and output row with its original data using bounded CPU buffers. Reports hashes for both tables. |
| `.\v2.ps1 python verify_pilot_inputs.py` | Checks the 1,048 training and 32 validation examples including labels, positions, answer masking and generation prompts. |
| `.\v2.ps1 python verify_pilot_parity.py` | Decodes only 32 training fixtures. Compares hashes, sampled timestamps, patch inputs, native multimodal positions and original prompt IDs. |
| `.\v2.ps1 python benchmark_pilot_readers.py` | Measures reader overhead using 256 warmed training clips and 4–20 workers. Actual training and cold SSD throughput require separate measurements. |

Once the cache is idle, the separate GPU check is `.\v2.ps1 python verify_pilot_logits.py`. It takes both job locks, refuses incomplete jobs and runs inference only. It compares 32 directly encoded clips against their stored BF16 features and the corresponding target-position logits from the same fresh compact decoder with the two new blocks bypassed. It reports exact matches, numerical deviations and top prediction changes in `runs/preflight/gpu_parity.json`. Review differences before training. This comparison isolates the cache path. It does not measure the effect of reducing the vocabulary or quantizing the decoder.

Run `.\v2.ps1 python verify_gpu_replay.py` to replay the original four-clip groups, isolate batch and attention effects and check a joint forward pass on the longest pilot input. This requires `runs/preflight/pilot_inputs.json`. Use `.\v2.ps1 python verify_gpu_replay.py --isolation` for the blank-neighbor controls. These inference-only checks write `gpu_replay.json` and `gpu_isolation.json` there. The original single-clip comparison still reports a failure for any mismatch.

### Optional CUDA acceleration for the decoder

On the Windows workstation, the [Triton and Flash Linear Attention packages](requirements-fastpath.txt) live in a separate directory. The default environment and cache worker stay independent. Recreate that directory from V2 with the following command.

```powershell
uv pip install --python .venv\Scripts\python.exe --target .cache\fastpath-cu130 --no-deps --only-binary :all: -r requirements-fastpath.txt
```

The [runtime](qwen_runtime.py) selects the bundled TinyCC, CUDA headers, driver library and PTX assembler in the worker process. The pilot selects the fused profile when the directory exists. `S2S_QWEN_PROFILE` accepts `reference`, `fla` or `fused`. Set `S2S_GPU_LOOKUP=0` to leave the frozen table on the CPU and `S2S_PRELOAD=0` to disable overlapping prompt preparation and CUDA uploads. Profile settings are part of the recovery signature. Change settings between experiments, never during a recovery.

The [benchmark](benchmark_qwen.py) runs on CUDA in evaluation mode with no optimizer. Each command runs in a fresh process. Run matched pairs in the listed order. Results stay in `runs/preflight/speed_*.json`. Compilation and loading are separate from the timed passes.

| Profiles for `.\v2.ps1 python benchmark_qwen.py <profile>` | Measurement |
|---|---|
| `gpu_reference`, `gpu_fast` | All parameters and inputs on CUDA. Median of three passes over 32 training examples using CUDA events. |
| `pilot_reference`, `pilot_fast` | First eight windows of the pilot sampler with actual reads, tokenization, transfer and target scoring. Both use GPU lookup. |
| `reference`, `fla`, `fused`, `pipeline` | Individual kernel options followed by the [preloader](pilot_preload.py), GPU lookup, worker and batch comparisons. |

Those forward timings exclude backward and parameter updates. The pinned Triton path can change BF16 rounding.

### Complete GPU checks

The [update benchmark](benchmark_update.py) uses the [same update](pilot_step.py) as the trainer on 16 real clips. It checks frozen parameters, gradients and changes in both ASL blocks and LoRA, restores the initial weights after every trial and writes only measurements under `runs/preflight`. The mixed sample needs `pilot_inputs.json`. Run one command at a time on an idle GPU.

| Command after `.\v2.ps1 python` | Check |
|---|---|
| `benchmark_update.py reference` | Ordinary CUDA kernels and AdamW variants |
| `benchmark_update.py fused --trials warmup original keep4 keep8 keep12` | Speed and memory as more activations stay resident |
| `benchmark_update.py fused --sample tuned --trials warmup original keep8` | All six media sources, longest pilot sequence and an in-memory save and restore |
| `benchmark_update.py fused --sample recovery --trials warmup single` | Reduced-memory retry on the same mixed examples |
| `benchmark_mtp.py --per-domain 16 --limit 128` | Greedy and two MTP generation paths on the same 32 validation prompts |

See [measured results](V2_TRAINING_STRATEGY.md#full-update-and-generation-checks). The fused profile retains activations for eight blocks when memory permits. Greedy validation is the default. `S2S_MTP=pair` tests two-token verification, which changed outputs in this configuration. `S2S_MTP=serial` checks drafts against ordinary one-token decoding at extra cost. All three choices use the same compact vocabulary. Keep the generation mode fixed for a run.

## One-epoch pilot

Review the [cache replay and GPU checks](V2_TRAINING_STRATEGY.md) before launching. The launcher checks cache completion and signature. It cannot establish output equivalence or predict GPU peak. No automatic launch follows caching.

| Action | Command |
|---|---|
| Start one pilot after approval | `.\v2.ps1 pilot` |

[Pilot inputs](train_data.py) use seed 42 and original task-manifest offsets. The 1,048 training examples include 1,024 How2Sign clips stratified by frame count as a duration proxy and 24 examples across the other five sources. Validation uses 16 How2Sign and 16 OpenASL clips selected from existing validation manifests. The pilot reads this subset from the completed validation cache into RAM. Machines without a configured validation plan can encode directly. Test features stay outside the pilot. Report chrF and BLEU by source with equal-domain means. This small sample checks operation and throughput.

[The model](train_model.py) adds spatial and temporal residuals to the merged grid and rank-8 query/value LoRA in the eight full-attention layers. Feed-forward weights use double-quantized NF4. Attention and compute use BF16. The frozen input lookup uses the GPU with the accelerated profile and the CPU with the reference profile. [The trainer](train_pilot.py) prefetches selected tensor ranges, varies microbatch size by visual cost and memory, accumulates up to 16 examples, and scores only target tokens and EOS. It uses direct-answer mode for the ASL prompts. The native reasoning template remains available. A checkpoint bundles the trainable parameters, optimizer and scheduler, sampler and RNG states, validation metrics, classifier and tokenizer artifacts. BF16 uses no loss scaler.

## Full training

The [tiny fit](verify_tiny.py) uses 16 train-only examples across six sources. It checks the target masks, same-task input swaps, gradient flow, memorization and exact greedy replay after restoration. Only measurements persist. The pilot starts from the original seed. After it commits, [review the pilot](review_pilot.py) against D before the independent [full run](train_full.py).

| Action | Command |
|---|---|
| Run the disposable training check | `.\v2.ps1 python verify_tiny.py` |
| Verify the saved pilot and recompute its metrics | `.\v2.ps1 python review_pilot.py` |
| Start the authorized full run in the foreground | `.\v2.ps1 full` |

Full training starts from the seed-42 weights used for baseline D with a fresh optimizer. The [sampler](full_data.py) applies the six-source [curriculum](V2_TRAINING_STRATEGY.md#multi-task-curriculum). Each epoch has 16,000 draws, 1,000 updates and 1,962 validation translations. Scores refresh during validation and are final once the epoch commits. The equal-weight mean of the two corpus chrF scores selects the best checkpoint across the entire run.

Foundation, Translation and Refinement each track their own best chrF and patience. The first validation in each phase sets its baseline. Five consecutive validations without a new phase best advance training to the next phase. Refinement has only four epochs, so its phase limit takes effect first. The phase limits are 6, 8 and 4 epochs. An early transition shortens the run. The original 18,000-update learning-rate curve continues from the saved optimizer step, with 900 warmup steps only at the start. See the phase metrics under runs/full/.


The [translation checks](translation_checks.py) run on CPU with the validation scorer. Each report under `runs/evaluation/translation_checks/` identifies its exact checkpoint. It includes repetition, output lengths hitting the token limit, same-source comparisons and a fixed 32-clip review panel. These observations do not affect checkpoint selection.

The [epoch 7 retry](V2_TRAINING_STRATEGY.md#translation-retry-from-epoch-7) and [epoch 8 alignment continuation](V2_TRAINING_STRATEGY.md#contrastive-alignment-from-epoch-8) are historical. The local archive index is `preserved_weight/before_epoch3_restart/index.csv`. For experimental decisions compare completed epochs with the same epoch and phase of the prior run. The automatic comparison with preserved epochs 7 and 9 is a milestone report only. Local matched scores and CPU analyses are under `runs/evaluation/cpu_review/`.

## Recovery and scoring

Rerun the same foreground command with unchanged inputs to restart from the last validated epoch. Incomplete epochs are discarded. On a memory allocation failure the launcher retries once in a fresh process with reduced memory use. Run the CPU scorer with `.2.ps1 python epoch_bleurt.py` after installing its [dependencies](ENVIRONMENT.md). See [QLoRA](QLORA96.md) for the optional stage and its original parent requirements.
