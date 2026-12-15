# ASL Sign to Speech LLM

See [Inference engine and demo tasks](teammate.md) to start development on CPU with synthetic clips.

V2 is a Windows research pipeline for continuous ASL video to English. It covers dataset selection, vocabulary pruning, frozen Qwen3.5-9B-Base feature extraction and a one-epoch pilot trainer. The trainer is CPU-tested only. Model training has not started. This repository contains source, setup instructions and the [dataset catalogue](dataset_catalogue.csv). Downloaded weights, media, caches, personal run state and generated manifests stay local.

## Project guide

- [Roadmap](V2_ROADMAP.md) · [Architecture](V2_ARCHITECTURE.md) · [V1 lessons](V2_NOTES.md) · [Inference and product engineering](teammate.md)
- [Training strategy](V2_TRAINING_STRATEGY.md) · [Vocabulary audit](VOCABULARY.md) · [Maintainer tools](tools/README.md)
- [Capacity study](CAPACITY.md) · [Storage migration](AFTER_MIGRATION.md) · [VRAM planner](V2_VRAM_PLANNER.html) (open the HTML locally)

On 15 December 2026 the local training cache completed all 240,723 examples. A [separate replay](CACHE_INTEGRITY.md) matched 11,040 OpenASL clips bit for bit. Real-model GPU pilot checks and translation evaluation remain pending.

## Setup

Use PowerShell 7, Git, uv, Python 3.13, FFmpeg on PATH and an NVIDIA GPU with a compatible driver. The environment below pins the Windows CUDA 13.0 wheels.

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match -r requirements-v2.txt
.\v2.ps1 download
.\v2.ps1 python test_recovery.py
```

The downloader resumes partial files and verifies HF blob or LFS content digests against a pinned revision. Each machine needs its own weights and dataset selection. The local model root is `models/original/Qwen3.5-9B-Base`. [Storage paths](storage_paths.py) default to the sibling `dataset` folder (`E:\Sign2Speech\dataset` on the workstation). Prepared inputs and selection manifests live under its `V2.0` subdirectory. Set `S2S_DATA` to override the input root and `S2S_FEATURE_CACHE` independently to override the feature destination. See [ingest](INGEST.md) and [selection](SELECTION.md) for the expected raw inputs and manifest order. The catalogue links are metadata only. Keep the shared tree available even when an archive exists.

## Cache and controls

```powershell
.\v2.ps1 python audit_vocab.py
.\v2.ps1 python feature_cache.py --probe
.\v2.ps1 cache
```

This is inference-only extraction of frozen merged visual embeddings on training rows. The default job skips validation and test. The optional [validation queue](validation_cache.py) uses a separate signature, output directory and progress files for sentence and word validation only. Its routing has CPU tests. GPU execution remains unverified. The pilot still prepares its own validation examples in RAM. Each verified 32-example shard under `G:\sign2speech\dataset\V2.0\<signature>` carries IDs, original hashes, grids, frame indices and timestamps. A signature separates versions. The 224-square letterboxed profile samples up to 32 frames per sentence or 16 per isolated sign across the full clip. Stills use a repeated pair. Check tokenizer/processor and logit equivalence before using features for optimization. Budget about 786 GiB for the current BF16 cache plus the 60 GiB reserve and filesystem overhead on the feature drive.

The cache visits datasets in increasing order of estimated BF16 storage. MS-ASL comes first, followed by ASL Alphabet, WLASL, ASL Citizen, How2Sign and OpenASL. The original shard IDs, clip order and four-clip batches stay fixed. A shard spanning two sources runs with the earlier scheduled source and credits each clip to its own dataset.

The CPU pool allows up to 40 loaders on this 24-thread workstation. The dashboard shows the current slot limit and ceiling. The scheduler increases slots when the encoder waits for CPU inputs and reduces them when clips are already ready, CPU load is high or RAM is tight. The RAM guard also checks each clip before decoding. The two hardware decode streams are separate. Set `S2S_WORKERS` before launch to change the ceiling. See `runs/cache/loader_progress.csv` for wait times, peak concurrent CPU loaders and adjustment reasons.

NVDEC and Radeon D3D11VA each receive a share of eligible 8-bit H.264 clips according to measured service times and backlog. MPEG-4 Part 2 and stills stay on CPU. The first hardware result per dataset and device, then every 128th, is compared with software RGB frames, indices and timestamps. A mismatch uses the CPU result and disables that path for the dataset in this process. Unsupported streams fall back to CPU.

The RTX processes four clips at a time. Each temporal pair attends independently within its 14 × 14 spatial grid. Up to 10 writers flush and verify files concurrently. The encoder releases decoded frames before handing off CPU-resident BF16 tensors and metadata. The queue grows on demand to 64 outstanding shards, including writes in progress and verified files awaiting publication. The encoder waits when the queue fills and drains it when available RAM runs low. Set `S2S_WRITERS` from 1 to 10 and `S2S_WRITE_DEPTH` from 1 to 64 before launch. Run `.\v2.ps1 python test_cache_writer.py` to test parallel writes, ordering, failure handling and disk space checks.

The dashboard separates the CPU loader limit from active G drive writers. **Queue** counts shards waiting for a writer. **Ready** counts verified shards awaiting publication in the original order. **Buffered** includes both groups and active writes. **Buffer RAM** counts pending tensor bytes. Only a verified file renamed to its final `.safetensors` name counts toward progress. After interruption, the worker rechecks completed files and rebuilds unfinished `.partial` and `.ready` shards. Writer events and durations are in `runs/cache/writer_pool.csv`. The display estimates remaining time from up to 60 recent committed shards, so the estimate changes with the input mix. Decoder counts cover the current process. Detailed samples are in `runs/cache/decoder_progress.csv`.

ASL Citizen, How2Sign and OpenASL use separate CUDA streams for transfers while keeping BF16 and the original groups of four. On each launch, the first new single-dataset shard for each of these sources is computed both ways from the same decoded frames. If any feature bit or metadata field differs, the worker uses the original encoder for that source. Mixed shards always use the original path. Set `$env:S2S_STREAMS='0'` before launch to disable overlap. To compare both paths with the cache worker idle, run `.\v2.ps1 python benchmark_streams.py`. The report in `runs/capacity/stream_bench.json` measures encoding with predecoded inputs and excludes disk writes.

`.\v2.ps1 cache` opens an in-place table and starts the cache supervisor if idle. `.\v2.ps1 dashboard` attaches a view without launching any worker. Use `/detach` to close just the dashboard and reopen it with the same dashboard command. For a job originally launched in a scrolling terminal, keep that original terminal minimized while the job runs. It still hosts the supervisor. New jobs launched by the dashboard run the supervisor separately and record its output in `runs/cache/console.log`.

Type a command in the live terminal or run `.\v2.ps1 pause` etc. from another terminal. A leading slash is accepted. Use separate shells for independent projects.

| Command | Effect |
|---|---|
| status | Last event and last completed progress snapshot |
| pause or release | Exit the worker, release memory and keep the controller open |
| resume | Restart from committed work. After stop or reboot use `.\v2.ps1 resume` |
| retry | Discard in-flight work and relaunch the worker |
| stop | Release resources and exit the supervisor |
| detach | Close only the dashboard |

After an interruption, the next cache launch verifies and skips completed shard IDs and overwrites an unfinished shard. Progress snapshots stay on disk while paused. Logs live in `runs/cache/interrupts.csv` backed by SQLite. If Excel holds the CSV open, close it and request status to regenerate the file.

## Offline trainer checks

After the training-only vocabulary audit, run these commands from the V2 directory. None starts caching or training.

```powershell
.\v2.ps1 python train_vocab.py
.\v2.ps1 python verify_train_inputs.py
.\v2.ps1 python -m unittest discover
```

[Vocabulary preparation](train_vocab.py) writes the reversible maps, tokenizer, chat template, processor and configs to the ignored `models/vocab-147456` folder. The 147,456 rows include 243 reserved slots excluded from generation. [Input checks](verify_train_inputs.py) compare all training targets with the original tokenizer and check the decoder and head tensor headers. The loader gathers the selected embedding and output rows separately at launch. The original checkpoint stays intact.

## One-epoch pilot

Before launching, verify real cached versus directly encoded logits and run the separate small GPU memory, gradient and recovery checks. These checks require an idle cache and explicit authorization. The launcher checks cache completion and signature. It cannot establish output equivalence or predict GPU peak. No automatic launch follows caching.

| Action | Command |
|---|---|
| Read training status | `.\v2.ps1 status train` |
| View the training dashboard | `.\v2.ps1 train-dashboard` |
| Start one pilot after approval | `.\v2.ps1 pilot` |
| Pause or release | `.\v2.ps1 pause train` or `.\v2.ps1 release train` |
| Resume or retry | `.\v2.ps1 resume train` or `.\v2.ps1 retry train` |
| Stop | `.\v2.ps1 stop train` |

Use the same slash commands in the training dashboard. Commands without a job name in PowerShell still target the cache. The dashboard reads `runs/train`. The folder holds training, validation, hardware, throughput, checkpoint and interrupt CSVs, the supervisor log and the local checkpoint bundle. After stop or reboot resume explicitly. A failed or interrupted first epoch restarts from its seed. Only a completed validation with finite loss and chrF permits an atomic commit. A committed pilot cannot advance to a second epoch.

[Pilot inputs](train_data.py) use seed 42 and original task-manifest offsets. The 1,048 training examples include 1,024 How2Sign clips stratified by frame count as a duration proxy and 24 examples across the other five sources. Validation uses 16 How2Sign and 16 OpenASL clips selected from existing validation manifests. Encode these in RAM and release vision before loading the decoder. Test rows stay sealed. Report chrF and BLEU by source with equal-domain means. This small sample checks operation and throughput.

[The model](train_model.py) adds spatial and temporal residuals to the merged grid and rank-8 query/value LoRA in the eight full-attention layers. Feed-forward weights use double-quantized NF4. Attention and compute use BF16. The frozen input lookup stays on the CPU. [The trainer](train_pilot.py) prefetches selected tensor ranges, varies microbatch size by visual cost and memory, accumulates up to 16 examples, and scores only target tokens and EOS. It uses direct-answer mode for the ASL prompts. The native reasoning template remains available. A checkpoint bundles the trainable parameters, optimizer and scheduler, sampler and RNG states, validation metrics, classifier and tokenizer artifacts. BF16 uses no loss scaler.
