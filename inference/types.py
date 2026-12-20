"""Public request and response types for the inference harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from typing import Any


SCHEMA_VERSION = "v1"


@dataclass(frozen=True)
class TranslateOptions:
    """Resource limits and generation-independent options for a request."""

    max_input_bytes: int = 2_000_000_000
    max_decoded_frames: int = 10_000
    max_duration_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.max_input_bytes <= 0 or self.max_decoded_frames <= 0:
            raise ValueError("inference limits must be positive")
        if self.max_duration_seconds is not None and self.max_duration_seconds <= 0:
            raise ValueError("max_duration_seconds must be positive when set")

    @classmethod
    def from_value(cls, value: "TranslateOptions | dict[str, Any] | None") -> "TranslateOptions":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if isinstance(value, dict):
            known = {item.name for item in fields(cls)}
            unknown = set(value) - known
            if unknown:
                raise ValueError(f"Unknown inference options: {', '.join(sorted(unknown))}")
            return cls(**value)
        raise TypeError("options must be a TranslateOptions instance, a mapping, or None")


@dataclass(frozen=True)
class InferenceError:
    code: str
    message: str
    retryable: bool = False


@dataclass(frozen=True)
class MediaMetadata:
    """Safe facts about a prepared clip. Width and height are upright display size."""

    source_frames: int
    sampled_frames: int
    frame_indices: list[int]
    timestamps_seconds: list[float]
    source_width: int
    source_height: int
    rotation_degrees: int = 0
    prepared_width: int = 224
    prepared_height: int = 224


@dataclass(frozen=True)
class TranslationResult:
    """One result for each submitted clip, always in submission order."""

    request_id: str
    input_index: int
    backend: str
    elapsed_ms: int
    text: str | None = None
    error: InferenceError | None = None
    media: MediaMetadata | None = None
    history_turns: int | None = None  # Earlier session turns used as context.
    schema_version: str = SCHEMA_VERSION

    @property
    def ok(self) -> bool:
        return self.error is None

    def as_dict(self) -> dict[str, Any]:
        """Return JSON-safe data without exposing the caller's filesystem path."""
        return asdict(self)


@dataclass(frozen=True)
class PreparedClip:
    """Internal media representation passed to a backend after validation.

    ``history`` holds the session's earlier turns, oldest first. Pixels, text and
    session identifiers are left out of ``repr`` so they cannot reach a log.
    """

    frames: Any = field(repr=False)
    metadata: MediaMetadata
    session_id: str | None = field(default=None, repr=False)
    history: tuple[Turn, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class Turn:
    """One finished session turn: the clip with its visual context, and its text."""

    clip: PreparedClip
    text: str = field(repr=False)
