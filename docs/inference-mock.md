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

Generate a short, local fixture and run it through the CLI:

```powershell
.\.venv-inference\Scripts\python.exe -m inference.fixture sample.mp4
.\.venv-inference\Scripts\python.exe -m inference --backend mock sample.mp4
.\.venv-inference\Scripts\python.exe -B -m unittest tests.test_inference -v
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

`translate` is stateless by default. `session_id` is accepted now so future
conversation support does not change the call shape, but mock mode does not
retain history. Options are `max_input_bytes`, `max_decoded_frames` and
`max_duration_seconds`; unknown options are rejected.

## Errors

Input problems are never retryable and never reach the backend:
`input_not_found`, `empty_input`, `input_too_large`, `input_too_long`,
`too_many_frames`, `no_video_stream`, `no_frames`, `corrupt_video`,
`invalid_video`, `invalid_timestamps`, `unsupported_rotation`, `changed_video`
and `media_processing_failed`. Backend problems are `backend_unavailable` and
`backend_failed` (retryable). A failing backend is reported, never replaced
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
