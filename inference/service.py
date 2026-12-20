"""Public orchestration function shared by the CLI and future clients."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Sequence
from uuid import uuid4

from .backends import InferenceBackend, resolve_backend
from .errors import BackendUnavailableError, InferenceInputError
from .media import prepare_clip
from .types import InferenceError, TranslateOptions, TranslationResult


def _failure(
    request_id: str, index: int, backend: str, started: float, code: str, message: str, *, retryable: bool = False
) -> TranslationResult:
    return TranslationResult(
        request_id=request_id,
        input_index=index,
        backend=backend,
        elapsed_ms=round((time.perf_counter() - started) * 1000),
        error=InferenceError(code, message, retryable),
    )


def translate(
    clips: Sequence[str | Path],
    *,
    session_id: str | None = None,
    options: TranslateOptions | dict | None = None,
    backend: str | InferenceBackend | None = None,
) -> list[TranslationResult]:
    """Translate clips independently, returning one safe result in input order per clip.

    The mock backend is the only bundled backend. Its output is explicitly labeled
    and is not an ASL translation. A failing backend is reported as an error and
    never replaced by mock output.
    """
    if isinstance(clips, (str, Path)):
        raise TypeError("clips must be a sequence of paths, not a single path")
    request_options = TranslateOptions.from_value(options)
    submitted = list(clips)
    if not submitted:
        return []
    try:
        selected_backend = resolve_backend(backend)
    except BackendUnavailableError as error:
        started = time.perf_counter()
        return [
            _failure(str(uuid4()), index, str(backend), started, "backend_unavailable", str(error))
            for index in range(len(submitted))
        ]

    results: list[TranslationResult] = []
    for index, clip in enumerate(submitted):
        started = time.perf_counter()
        request_id = str(uuid4())
        name = selected_backend.name
        # Stage 1: media. prepare_clip raises only InferenceInputError.
        try:
            prepared = prepare_clip(clip, request_options, session_id=session_id)
        except InferenceInputError as error:
            results.append(_failure(request_id, index, name, started, error.code, str(error)))
            continue
        # Stage 2: backend. Its failures are labeled separately from bad input.
        try:
            text = selected_backend.translate(prepared, request_options)
        except BackendUnavailableError as error:
            results.append(_failure(request_id, index, name, started, "backend_unavailable", str(error)))
            continue
        except Exception:
            results.append(
                _failure(
                    request_id,
                    index,
                    name,
                    started,
                    "backend_failed",
                    "The inference backend failed while processing this clip.",
                    retryable=True,
                )
            )
            continue
        results.append(
            TranslationResult(
                request_id=request_id,
                input_index=index,
                backend=name,
                elapsed_ms=round((time.perf_counter() - started) * 1000),
                text=text,
                media=prepared.metadata,
            )
        )
    return results
