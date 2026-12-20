"""Backend protocol and the deterministic development implementation."""

from __future__ import annotations

from typing import Protocol

from .errors import BackendUnavailableError
from .types import PreparedClip, TranslateOptions


class InferenceBackend(Protocol):
    name: str

    def translate(self, clip: PreparedClip, options: TranslateOptions) -> str:
        """Return English text for a prepared clip or raise an actionable error.

        Earlier session turns are in ``clip.history``. A backend may also define
        ``translate_batch(clips, options)``, returning one text per clip in order.
        The engine then calls that instead, and an exception fails the whole batch.
        """


class MockBackend:
    """A deterministic placeholder that must never be presented as translation."""

    name = "mock"

    def translate(self, clip: PreparedClip, options: TranslateOptions) -> str:
        meta = clip.metadata
        return f"[MOCK] {meta.sampled_frames} of {meta.source_frames} frames sampled"


def resolve_backend(backend: str | InferenceBackend | None) -> InferenceBackend:
    if backend is None or backend == "mock":
        return MockBackend()
    if isinstance(backend, str):
        raise BackendUnavailableError(
            f"Backend '{backend}' is unavailable. A versioned trained-model bundle is required for real inference."
        )
    if not hasattr(backend, "translate") or not hasattr(backend, "name"):
        raise TypeError("backend must be 'mock' or implement the inference backend protocol")
    return backend
