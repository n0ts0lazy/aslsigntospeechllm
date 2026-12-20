"""Public call shared by the CLI and future clients."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Sequence
from uuid import uuid4

from .backends import InferenceBackend
from .engine import InferenceEngine
from .errors import BackendUnavailableError
from .types import InferenceError, TranslateOptions, TranslationResult

_shared: InferenceEngine | None = None
_shared_lock = threading.Lock()


def _shared_engine() -> InferenceEngine:
    """Return the process-wide mock engine, which keeps sessions between calls."""
    global _shared
    with _shared_lock:
        if _shared is None:
            _shared = InferenceEngine("mock")
        return _shared


def translate(
    clips: Sequence[str | Path],
    *,
    session_id: str | None = None,
    options: TranslateOptions | dict | None = None,
    backend: str | InferenceBackend | None = None,
) -> list[TranslationResult]:
    """Translate clips, returning one safe result in input order per clip.

    Calls are stateless unless ``session_id`` is given. A session lasts between
    calls in this process until it is reset or expires.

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
    if backend is None or backend == "mock":
        return _shared_engine().translate(submitted, session_id=session_id, options=request_options)
    if session_id is not None and not isinstance(backend, str):
        raise ValueError("Create an InferenceEngine to keep a session with a custom backend")
    try:
        engine = InferenceEngine(backend)
    except BackendUnavailableError as error:
        failure = InferenceError("backend_unavailable", str(error))
        return [
            TranslationResult(str(uuid4()), index, str(backend), elapsed_ms=0, error=failure)
            for index in range(len(submitted))
        ]
    with engine:
        return engine.translate(submitted, options=request_options)


def reset_session(session_id: str) -> bool:
    """Forget a session started through ``translate``. Returns False if it was unknown."""
    return _shared_engine().reset(session_id)
