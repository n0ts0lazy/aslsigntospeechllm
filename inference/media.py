"""CPU-only video validation and preprocessing that matches the V2 training cache.

Parity reference: ``fit`` and ``decode`` in ``vision_features.py``. Any change to
frame selection, resizing or padding here must be mirrored there (and vice versa),
otherwise the served model sees different pixels from the ones it was trained on.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Callable

import av
import cv2
import numpy as np

from .errors import InferenceInputError
from .types import MediaMetadata, PreparedClip, TranslateOptions

TARGET_SIZE = 224
PAD_VALUE = 127
MAX_SAMPLED_FRAMES = 32  # Sentence profile; isolated signs used 16 during caching.

_DECODE_ERRORS = (av.FFmpegError, OSError, ValueError, EOFError)


def _validate_file(path: Path, options: TranslateOptions) -> None:
    if not path.is_file():
        raise InferenceInputError("input_not_found", "The submitted video file is unavailable.")
    size = path.stat().st_size
    if size == 0:
        raise InferenceInputError("empty_input", "The submitted video file is empty.")
    if size > options.max_input_bytes:
        raise InferenceInputError("input_too_large", "The submitted video exceeds the configured byte limit.")


def _rotation_turns(frame: object) -> int:
    """Return counter-clockwise quarter turns that make a frame display upright.

    PyAV reports the display-matrix angle in degrees counter-clockwise. Phone
    portrait recordings usually carry -90 (stored landscape, shown portrait).
    Non-right angles are not expected from cameras and are rejected.
    """
    angle = getattr(frame, "rotation", 0) or 0
    turns, remainder = divmod(round(float(angle)), 90)
    if remainder:
        raise InferenceInputError("unsupported_rotation", "The submitted video uses an unsupported rotation angle.")
    return turns % 4


def _upright(rgb: np.ndarray, turns: int) -> np.ndarray:
    return np.ascontiguousarray(np.rot90(rgb, turns)) if turns else rgb


def _check_stop(should_stop: Callable[[], bool] | None) -> None:
    if should_stop is not None and should_stop():
        raise InferenceInputError("cancelled", "The request was cancelled.")


def _timeline(
    path: Path, options: TranslateOptions, should_stop: Callable[[], bool] | None = None
) -> tuple[list[float], int, int, int]:
    """Decode once for timing only, bounding frame count before keeping any pixels.

    Returns normalized timestamps, upright display width and height, and the
    rotation in quarter turns.
    """
    timestamps: list[float] = []
    width = height = turns = 0
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise InferenceInputError("no_video_stream", "The submitted file has no video stream.")
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            fallback_rate = float(stream.average_rate or 25)
            for index, frame in enumerate(container.decode(stream)):
                _check_stop(should_stop)
                if index >= options.max_decoded_frames:
                    raise InferenceInputError(
                        "too_many_frames", "The submitted video exceeds the configured decoded-frame limit."
                    )
                if frame.width <= 0 or frame.height <= 0:
                    raise InferenceInputError("invalid_video", "The submitted video has invalid frame dimensions.")
                if index == 0:
                    turns = _rotation_turns(frame)
                width, height = (frame.height, frame.width) if turns % 2 else (frame.width, frame.height)
                stamp = float(frame.time) if frame.time is not None else index / fallback_rate
                timestamps.append(stamp)
    except InferenceInputError:
        raise
    except _DECODE_ERRORS as error:
        raise InferenceInputError("corrupt_video", "The submitted video could not be decoded.") from error
    if not timestamps:
        raise InferenceInputError("no_frames", "The submitted video contains no decodable frames.")
    first = timestamps[0]
    normalized = [stamp - first for stamp in timestamps]
    if not all(math.isfinite(stamp) for stamp in normalized) or any(
        later < earlier for earlier, later in zip(normalized, normalized[1:])
    ):
        raise InferenceInputError("invalid_timestamps", "The submitted video has invalid or non-monotonic timestamps.")
    if options.max_duration_seconds is not None and normalized[-1] > options.max_duration_seconds:
        raise InferenceInputError("input_too_long", "The submitted video exceeds the configured duration limit.")
    return normalized, width, height, turns


def _sample_indices(timestamps: list[float]) -> list[int]:
    """Nearest frames to evenly spaced times across the full timeline, endpoints included."""
    count = min(MAX_SAMPLED_FRAMES, max(2, 2 * (len(timestamps) // 2)))
    targets = np.linspace(0.0, timestamps[-1], count)
    values = np.asarray(timestamps)
    return [int(np.abs(values - target).argmin()) for target in targets]


def _fit_rgb(rgb: np.ndarray) -> np.ndarray:
    """Letterbox to 224 x 224 with gray padding, exactly as ``vision_features.fit``."""
    height, width = rgb.shape[:2]
    scale = TARGET_SIZE / max(height, width)
    height, width = max(1, round(height * scale)), max(1, round(width * scale))
    y, x = (TARGET_SIZE - height) // 2, (TARGET_SIZE - width) // 2
    result = np.full((TARGET_SIZE, TARGET_SIZE, 3), PAD_VALUE, dtype=np.uint8)
    result[y : y + height, x : x + width] = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    return result


def prepare_clip(
    clip: str | Path,
    options: TranslateOptions,
    *,
    session_id: str | None = None,
    should_stop: Callable[[], bool] | None = None,
) -> PreparedClip:
    """Validate and prepare one clip. Every failure is raised as InferenceInputError.

    The clip is decoded twice: first for timing and limits, then keeping only the
    selected frames, so memory stays bounded for long uploads. ``should_stop`` is
    polled for every frame so a cancelled request frees its decoder quickly.
    """
    try:
        return _prepare(Path(clip), options, session_id, should_stop)
    except InferenceInputError:
        raise
    except Exception as error:  # Media failures must never be reported as backend failures.
        raise InferenceInputError("media_processing_failed", "The submitted video could not be processed.") from error


def _prepare(
    path: Path, options: TranslateOptions, session_id: str | None, should_stop: Callable[[], bool] | None
) -> PreparedClip:
    _validate_file(path, options)
    timestamps, width, height, turns = _timeline(path, options, should_stop)
    indices = _sample_indices(timestamps)
    needed = set(indices)
    last_needed = max(needed)
    decoded: dict[int, np.ndarray] = {}
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            for index, frame in enumerate(container.decode(stream)):
                _check_stop(should_stop)
                if index in needed:
                    decoded[index] = _fit_rgb(_upright(frame.to_ndarray(format="rgb24"), turns))
                if index >= last_needed:
                    break
    except _DECODE_ERRORS as error:
        raise InferenceInputError("corrupt_video", "The submitted video could not be decoded.") from error
    if len(decoded) != len(needed):
        raise InferenceInputError("changed_video", "The submitted video changed while it was being processed.")
    metadata = MediaMetadata(
        source_frames=len(timestamps),
        sampled_frames=len(indices),
        frame_indices=indices,
        timestamps_seconds=[round(timestamps[index], 6) for index in indices],
        source_width=width,
        source_height=height,
        rotation_degrees=turns * 90,
    )
    return PreparedClip(np.stack([decoded[index] for index in indices]), metadata, session_id)
