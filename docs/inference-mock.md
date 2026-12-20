# CPU mock inference harness

The `inference` package is the stable outer interface for Sign2Speech V2. It
currently contains a deterministic **mock** backend, not an ASL translation
model. Mock output is always labelled `[MOCK]`, for example
`[MOCK] 10 of 11 frames sampled`.

## Local setup

Create a small CPU-only environment rather than installing the research
workstation stack:

```powershell
uv venv --python 3.13 .venv-inference
uv pip install --python .venv-inference/Scripts/python.exe -r requirements-inference.txt
```

## Try it offline

Generate a short, local fixture and run it through the CLI. There is also an
[upload page](upload-demo.md).

```powershell
.\.venv-inference\Scripts\python.exe -m inference.fixture sample.mp4
.\.venv-inference\Scripts\python.exe -m inference --backend mock sample.mp4
.\.venv-inference\Scripts\python.exe -B -m unittest tests.test_inference tests.test_engine -v
```

The CLI prints a JSON array in input order. Every result includes a request
ID, input index, backend, elapsed time, either text or an error, and safe media
metadata. It never includes the submitted file path. The exit status is `0`
when every clip succeeded and `1` when any clip returned an error; the JSON is
printed either way. `--max-duration SECONDS` rejects longer clips.

## Public Python call

```python
from inference import translate

results = translate(["first.mp4", "second.mp4"], backend="mock")
for result in results:
    print(result.input_index, result.text if result.ok else result.error.code)
```

`translate` is stateless by default. Options are `max_input_bytes`,
`max_decoded_frames` and `max_duration_seconds`; unknown options are rejected.
`elapsed_ms` runs from queueing to the result, so it includes waiting.

## Sessions

Pass a `session_id` to keep context between calls in the same process:

```python
from inference import reset_session, translate

translate(["first.mp4"], session_id="demo")
result = translate(["second.mp4"], session_id="demo")[0]
print(result.history_turns)  # 1
reset_session("demo")
```

- Clips in one call become consecutive turns. Each turn sees the frames,
  timestamps and text of every earlier successful turn. Failed and cancelled
  turns are left out.
- `history_turns` reports how many earlier turns were used. A value of 0 in a
  running conversation means the session was reset or expired.
- A reset settles unfinished requests as `session_reset` and drops any late
  result.
- A session expires after 30 idle minutes. Sessions live only in memory.
- History is never shortened. Going over a limit returns an error.
- Anyone who knows a session ID can continue or reset that session. A network
  adapter must tie IDs to its own users.

The CLI's `--session-id` lasts for one command.

## Queueing, batching and cancellation

`translate` uses one shared mock engine. Create an `InferenceEngine` to change
limits, cancel requests or keep sessions with your own backend:

```python
from inference import EngineConfig, InferenceEngine

with InferenceEngine("mock", EngineConfig(queue_capacity=8)) as engine:
    ticket = engine.submit("clip.mp4", session_id="demo")  # returns at once
    ticket.cancel()
    print(ticket.result().error.code)  # cancelled, unless it finished first
```

`submit` returns `queue_full` when there is no space. `engine.translate` waits
for space instead. `ticket.state` is `queued`, `running` or `finished`. Keep the
video file in place until `ticket.file_released()` is true, because a cancelled
request settles before its decoder has closed the file.

| `EngineConfig` | Default | Limit |
| --- | --- | --- |
| `decode_workers` | 2 | Clips decoded at the same time |
| `queue_capacity` | 32 | Unfinished requests, including running ones |
| `max_batch_clips` | 4 | Clips per backend call |
| `max_batch_frames` | 128 | Sampled frames per backend call, including history. A larger request runs alone. |
| `max_context_visual_tokens` | 262,144 | History plus the new clip, at 49 tokens per frame pair |
| `max_history_bytes` | 1 GiB | Frames kept across all sessions |
| `session_ttl_seconds` | 1,800 | Idle time before a session expires |

Ready clips are batched oldest first, without waiting for a batch to fill. They
must share the same options, and a session contributes one turn at a time.
Frame counts may differ within a batch, so the backend pads them, as
`Prompt.batch` in `train_data.py` does.

A backend needs `name` and `translate(clip, options)`. It can add
`translate_batch(clips, options)` to receive whole batches. Earlier turns are in
`clip.history`. The engine makes one backend call at a time.

Known limits: the context limit counts visual tokens only, because text needs
the maintainer's tokenizer. A running backend call cannot be interrupted, so its
result is discarded after a cancellation and `close` waits for it to return.
There is no backend timeout.

## Errors

Input problems are never retryable and never reach the backend:
`input_not_found`, `empty_input`, `input_too_large`, `input_too_long`,
`too_many_frames`, `no_video_stream`, `no_frames`, `corrupt_video`,
`invalid_video`, `invalid_timestamps`, `unsupported_rotation`, `changed_video`
and `media_processing_failed`. Scheduling outcomes are `queue_full`,
`session_storage_full` and `engine_closed` (all retryable), plus `cancelled`,
`session_reset` and `context_exceeded`. Backend problems are
`backend_unavailable` and `backend_failed` (retryable). A failing backend is reported, never replaced
with mock output.

## Preprocessing parity with training

`inference/media.py` mirrors `fit` and `decode` in `vision_features.py`, which
produced the frozen training cache. Change both together.

- Decode the full timeline, normalize timestamps to the first frame, reject
  non-finite or decreasing timestamps.
- Select `min(32, max(2, 2 * (frames // 2)))` nearest frames to evenly spaced
  times including both endpoints. A single frame becomes a repeated pair.
- Letterbox RGB into 224 × 224 with OpenCV `INTER_AREA` and gray padding (127).
- Frame indices and timestamps travel with each clip for the later
  vision/prompt backend.
- `requirements-inference.txt` pins PyAV, NumPy and OpenCV to the versions in
  `requirements-v2.txt`. A generated 10-bit HEVC clip decoded to different RGB
  values under PyAV 16.1 and 19.1, so do not loosen these pins on their own.

One deliberate difference: uploads with display rotation metadata (common for
phone portrait video) are rotated upright before letterboxing. The training
datasets are upright, so this keeps phone uploads in the same orientation.
`source_width`/`source_height` report the upright size and `rotation_degrees`
the correction applied. Rotation is tested with a generated MP4 that carries a
phone-style display matrix; it still needs checking against a real phone clip.

## Real-backend handoff

The future backend must receive the versioned model bundle, processor,
tokenizer, vocabulary mapping, chat template, stop IDs, generation settings,
spatial/temporal residual blocks, adapters, and reference fixtures from the
maintainer. Until that handoff, unavailable backends return
`backend_unavailable`.
