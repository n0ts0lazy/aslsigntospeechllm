# V2 media ingest

Run `.\.venv\Scripts\python.exe -B -u -X utf8 prepare.py` and `.\.venv\Scripts\python.exe -B monitor.py` in separate terminals. Install requirements.txt in the V2 environment and put FFmpeg on PATH. Only run one writer. Inputs live in E:\Sign2Speech\dataset and outputs in its V2.0 subdirectory. Resume only for an unchanged snapshot. Completed jobs are skipped and partial manifests resume after checking row identities. Interrupted pose archives restart. Check run.err and status.json for failures.

## Intake audit on 13 December 2026

Terra Light independently matched filenames and metadata. Counts below measure availability before decode.

| Dataset | Available | Expected | Unit |
| --- | ---: | ---: | --- |
| ASL Alphabet | 87,028 | 87,028 | Images, including 28 tests without del |
| WLASL | 21,083 | 21,083 | Precut videos |
| ASL Citizen | 83,399 | 83,399 | Videos joined on Video file, labeled with Gloss |
| MS-ASL | 1,400 | 1,838 | Selected clips only, 105 train classes |
| OpenASL | 96,533 | 98,420 | Sentence annotations across 1,976 of 2,043 sources |
| How2Sign | 35,129 | 35,263 | RGB clips joined on SENTENCE_NAME |
| ASL-LEX | 2,723 | 2,723 | Unique Code values, Latin-1 byte-preserving read |

How2Sign lacks 118 train, 2 validation and 14 test RGB files. Original timings describe the precut files. Realigned offsets require another check before use. Pose records and previews are audited separately. The pose pass checks JSON structure, body keypoint triples and empty detections. It does not establish synchronization with RGB or accuracy of signing.

## Source handling

- [OpenASL](https://github.com/chevalierNoir/OpenASL/blob/main/prep/crop_video.py) uses the supplied timestamps and boxes. FFmpeg cuts each sentence. The Windows port expands the box to a square, pads in black, resizes to 224 pixels and writes H.264 CRF 20 at 25 fps. Frames go directly to the encoder instead of intermediate PNGs. Output names use zero-based TSV row numbers for Windows compatibility. The original vid remains in the manifest.
- [MS-ASL](https://arxiv.org/abs/1812.01053) uses all available sources within the custom 105-class selection. Keep the official numeric IDs, synonym groups and signer IDs. Cut at annotated times and convert normalized y/x corners to x/y. Use a deterministic 224-pixel square signer crop. Random augmentation and temporal windows belong to training. Shared sources remain available for alternative crops.
- [WLASL](https://github.com/dxli94/WLASL) uses the supplied precut video IDs and vocabulary order. Flag finite YouTube annotations with inconsistent one-based inclusive length or 25 fps. Original full videos are unavailable for verifying or redoing those cuts.
- [ASL Citizen](https://github.com/microsoft/ASL-citizen-code/blob/main/I3D/aslcitizen_dataset.py) preserves split CSVs, glosses, signer and lexical codes. Record I3D centered indices with stride 1, 2 or 3 and padding length. Random endpoint padding, spatial transforms and normalization are deferred to loading.
- [How2Sign](https://how2sign.github.io/) uses the supplied sentence clips and original translation files. Keep realigned timestamps separate for full-length RGB. No project-specific minimum length or duration mismatch filter.
- [Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) preserves JPEGs and supplied splits. [ASL-LEX](https://asl-lex.org/download.html) verifies both published hashes and indexes Code to EntryID and LemmaID. The remaining lexical attributes stay in the original table.

The GPU column counts successful hardware decodes for the main rows. Archive previews are counted separately. CPU decoding handles WLASL and unsupported media. CPU encoding preserves the x264 settings. Missing source files, processing errors and review flags are separate. A successful decode cannot establish label correctness. No custom 16-frame rule is applied.

OpenASL has 573 available source IDs spanning splits. All available test sources also occur in training. MS-ASL has 19 saved rows marked for potential WLASL source overlap. Its validation and test splits cover 92 and 102 of the 105 labels. Preserve these caveats when reporting evaluation.

## Sequential queue

The writer processes one stage at a time. ASL-LEX, WLASL, Alphabet, MS-ASL, ASL Citizen, How2Sign RGB, How2Sign pose test, validation and training archives, then OpenASL. Queue time is excluded from the active stage estimate. Archive traversal is sequential with concurrent preview decoding.

The controller samples CPU usage, free memory, available VRAM and average source disk I/O latency every five seconds. The controller resolves the physical disk for the configured input drive at runtime. Worker limits apply to new tasks and running jobs can finish. The live dashboard shows busy workers against the current limit and decoder utilization. Archived RGB videos can use three simultaneous hardware decodes with CPU overflow. The queue uses CPU decoding for WLASL. See run.log for limit changes and run.err for failures.

The accelerated run uses a threaded ISA-L gzip reader and up to four JSON parser processes with batches of 256 frames. Preview decoding can grow to 24 workers. The current logs are accelerated.log and accelerated.err.

## Dedicated OpenASL run

Once How2Sign has saved all three pose indexes, use `.\.venv\Scripts\python.exe -B -u openasl_batch.py` for the OpenASL stage and for resumption. Start only one writer. Inspect openasl.log and openasl.err. The separate runner uses four processes sharing a work queue. It starts 32 concurrent clip jobs, adds work as CPU and I/O allow, and reduces dispatch under memory, disk or processor pressure. Each job can launch FFmpeg. Hardware decoding falls back to the CPU on unsupported clips.

The intermediate H.264 cut is piped to memory. The final H.264 file is checked by full decode before publication. No source cleanup is performed. SQLite stores completed rows by their original TSV position. The ordered JSONL may lag the dashboard while earlier clips are still running. Restarting rebuilds the ordered manifest and skips recorded rows with existing outputs. Use the same source snapshot. Failed or missing rows remain recorded for investigation.

The dashboard projects final output size using bytes per annotated second among successful clips. Initial estimates may change substantially. The writer stops issuing jobs when the source drive falls below 40 GiB free and drains pending work if possible. Individual clips also check free space before cutting. The forecast excludes small metadata overhead. A storage stop requires manual resumption after freeing space.

Test crop and codec equivalence using check_clips.py. Test out-of-order writing, missing media and resumption on a synthetic fixture using check_batch.py.

On 13 December 2026 the OpenASL stage restarted from zero with the x264 ultrafast preset on intermediate cuts only. Timestamp handling, square padding, resize, 25 FPS and final H.264 CRF 20 remain unchanged. The change can affect pixel values. All 15 benchmark clips matched source-method frame counts and crop coordinates, totaling 2,790 frames. The summed clip runtimes were 65.81 seconds for ultrafast and 157.93 seconds for the original method during concurrent processing. This comparison is not a queue completion forecast. The runner rejects checkpoints with a different preset. The timer uses completed weighted work for this run after its initial calibration.
