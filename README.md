# ASL Sign to Speech LLM

See [Inference engine and demo tasks](teammate.md) to start development on CPU with synthetic clips.

V2 is a Windows research pipeline for continuous ASL video to English. It currently covers dataset preparation, selection, vocabulary auditing, frozen Qwen3.5-9B-Base feature extraction and recovery utilities. Model training has not started. This repository contains source, setup instructions and the [dataset catalogue](dataset_catalogue.csv). Downloaded weights, media, caches, personal run state and generated manifests stay local.

## Setup

Use PowerShell 7, Git, uv, Python 3.13, FFmpeg on PATH and an NVIDIA GPU with a compatible driver. The environment below pins the Windows CUDA 13.0 wheels.

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe --index https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match -r requirements-v2.txt
.\v2.ps1 download
.\v2.ps1 python test_recovery.py
```

The downloader resumes partial files and verifies HF blob or LFS content digests against a pinned revision. Each machine needs its own weights and dataset selection. The local model root is `models/original/Qwen3.5-9B-Base`. Source preparation currently assumes `G:\sign2speech\dataset`. See [ingest](INGEST.md) and [selection](SELECTION.md) for the expected raw inputs and manifest order. The catalogue links are metadata only. Keep the shared tree available even when an archive exists.

## Cache and controls

```powershell
.\v2.ps1 python audit_vocab.py
.\v2.ps1 python feature_cache.py --probe
.\v2.ps1 cache
```

This is inference-only extraction of frozen merged visual embeddings on training rows. It skips validation and test. Each verified 32-example shard under `.cache/features` carries IDs, original hashes, grids, frame indices and timestamps. A signature separates versions. The 224-square letterboxed profile samples up to 32 frames per sentence or 16 per isolated sign across the full clip. Stills use a repeated pair. Check tokenizer/processor and logit equivalence before using features for optimization. Allow approximately 800 GiB free for a complete cache and headroom.

Type a command in the live terminal or run `.\v2.ps1 pause` etc. from another terminal. A leading slash is accepted. Use separate shells for independent projects.

| Command | Effect |
|---|---|
| status | Last event and last completed progress snapshot |
| pause or release | Exit the worker, release memory and keep the controller open |
| resume | Restart from committed work. After stop or reboot use `.\v2.ps1 resume` |
| retry | Discard in-flight work and relaunch the worker |
| stop | Release resources and exit the supervisor |

After an interruption, the next cache launch verifies and skips completed shard IDs and overwrites an unfinished shard. Progress snapshots stay on disk while paused. Logs live in `runs/cache/interrupts.csv` backed by SQLite. If Excel holds the CSV open, close it and request status to regenerate the file. Supply `train` as the job name only for an integrated training supervisor. There is no training entry point yet.

## Future trainer integration

Use `control.supervise` and call `parent_guard()` in the child. Call `EpochStore.run_one(restore, train, validate, save)` under a stable run signature covering model, tokenizer, code, split and settings. Restore the previous complete bundle or initialize using the configured seed. Save must serialize all adapters, spatial and temporal modules, optimizer, scheduler, scaler, sampler, RNG, early stopping and best-score state to the provided stream. Validation returns finite val_loss and chrf. An epoch commits only after validation and a flushed checkpoint. An uncommitted epoch is rerun in full. Keep the highest chrF bundle, latest and previous. After power loss relaunch explicitly. The synthetic tests cover process death, validation failure, corrupt state and control commands. Real model integration remains a separate milestone.
