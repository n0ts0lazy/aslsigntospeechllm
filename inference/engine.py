"""Bounded scheduling, batching and in-memory sessions over one backend.

Clips decode concurrently on a small thread pool. One dispatcher thread groups
prepared clips into batches and calls the backend, so a backend never sees two
calls at once. All shared state is guarded by ``_changed``.

A request is settled exactly once, by whichever comes first: its result, an
error, a cancellation, a session reset or shutdown. Work that finishes after that
is dropped. A reset also detaches the old session object, so late work has
nothing to write to.
"""

from __future__ import annotations

import contextlib
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterator, Sequence
from uuid import uuid4

from .backends import InferenceBackend, resolve_backend
from .errors import BackendUnavailableError, InferenceInputError
from .media import prepare_clip
from .types import InferenceError, PreparedClip, TranslateOptions, TranslationResult, Turn

VISUAL_TOKENS_PER_PAIR = 49  # One merged 7 x 7 grid per pair of sampled frames.
_POLL_SECONDS = 0.2  # Windows delivers Ctrl+C only between waits, so blocking calls wait in steps.


@dataclass(frozen=True)
class EngineConfig:
    """Limits shared by every request on one engine."""

    decode_workers: int = 2
    queue_capacity: int = 32  # Unfinished requests, including the ones running.
    max_batch_clips: int = 4
    max_batch_frames: int = 128  # Sampled frames, counting session history.
    max_context_visual_tokens: int = 262_144  # History plus the new clip. Excludes text.
    max_history_bytes: int = 2**30  # Retained frames across all sessions.
    session_ttl_seconds: float = 1800.0  # Idle time before a session expires.

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if value <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(eq=False)
class _Session:
    id: str
    turns: list[Turn] = field(default_factory=list)
    pending: deque[_Job] = field(default_factory=deque)
    last_used: float = field(default_factory=time.monotonic)
    holds: int = 0  # translate() calls still adding turns. Keeps an empty session findable by reset.
    was_reset: bool = False

    @property
    def frames(self) -> int:
        return sum(turn.clip.metadata.sampled_frames for turn in self.turns)

    @property
    def bytes(self) -> int:
        return sum(turn.clip.frames.nbytes for turn in self.turns)


@dataclass(eq=False)
class _Job:
    path: str | Path
    options: TranslateOptions
    index: int
    session: _Session | None = None
    request_id: str = field(default_factory=lambda: str(uuid4()))
    started: float = field(default_factory=time.perf_counter)
    future: Future = field(default_factory=Future)
    decoding: Future | None = None  # Set once admitted. Done means the video file is closed.
    clip: PreparedClip | None = None
    running: bool = False


class Ticket:
    """Handle for one submitted clip."""

    def __init__(self, engine: InferenceEngine, job: _Job) -> None:
        self._engine, self._job = engine, job

    @property
    def request_id(self) -> str:
        return self._job.request_id

    def done(self) -> bool:
        return self._job.future.done()

    @property
    def state(self) -> str:
        """``queued`` (including decoding), ``running`` in the backend, or ``finished``."""
        if self.done():
            return "finished"
        return "running" if self._job.running else "queued"

    def file_released(self) -> bool:
        """Whether the engine is done with the video file, so it can be deleted.

        A cancelled request settles at once, but its decoder may need a moment to stop.
        """
        return self._job.decoding is None or self._job.decoding.done()

    def result(self, timeout: float | None = None) -> TranslationResult:
        """Wait for the outcome. Raises TimeoutError without cancelling the request."""
        return self._job.future.result(timeout)

    def cancel(self) -> bool:
        """Settle the request as ``cancelled``. Returns False if it had already finished."""
        return self._engine._cancel(self._job)


class InferenceEngine:
    """Run requests for one backend. Use as a context manager or call ``close``."""

    def __init__(
        self, backend: str | InferenceBackend | None = None, config: EngineConfig | None = None
    ) -> None:
        self._backend = resolve_backend(backend)
        self._config = config or EngineConfig()
        self._changed = threading.Condition()
        self._jobs: list[_Job] = []  # Unfinished requests in admission order.
        self._sessions: dict[str, _Session] = {}
        self._closed = False
        self._decoders = ThreadPoolExecutor(self._config.decode_workers, thread_name_prefix="s2s-decode")
        self._dispatcher = threading.Thread(target=self._dispatch, name="s2s-dispatch", daemon=True)
        self._dispatcher.start()

    def __enter__(self) -> InferenceEngine:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def backend_name(self) -> str:
        return self._backend.name

    @property
    def pending(self) -> int:
        """Number of unfinished requests from every caller."""
        with self._changed:
            return len(self._jobs)

    def submit(
        self,
        clip: str | Path,
        *,
        session_id: str | None = None,
        options: TranslateOptions | dict | None = None,
    ) -> Ticket:
        """Queue one clip without waiting. A full queue settles the ticket as ``queue_full``."""
        request_options = TranslateOptions.from_value(options)
        _check_session_id(session_id)
        with self._changed:
            if self._closed:
                raise RuntimeError("The inference engine is closed")
            job = _Job(clip, request_options, index=0)
            if len(self._jobs) >= self._config.queue_capacity:
                self._fail(job, "queue_full", "The inference queue is full. Try again shortly.", retryable=True)
            else:
                self._admit(job, None if session_id is None else self._open_session(session_id))
            return Ticket(self, job)

    def translate(
        self,
        clips: Sequence[str | Path],
        *,
        session_id: str | None = None,
        options: TranslateOptions | dict | None = None,
    ) -> list[TranslationResult]:
        """Translate clips and return results in input order, waiting for queue space as needed.

        With a session, the clips become consecutive turns. Resetting that session
        also settles the clips this call has not queued yet.
        """
        if isinstance(clips, (str, Path)):
            raise TypeError("clips must be a sequence of paths, not a single path")
        request_options = TranslateOptions.from_value(options)
        _check_session_id(session_id)
        jobs: list[_Job] = []
        with self._held_session(session_id) as session:
            try:
                for index, clip in enumerate(clips):
                    jobs.append(_Job(clip, request_options, index))
                    self._admit_when_free(jobs[-1], session)
                return [self._wait(job) for job in jobs]
            except BaseException:  # Includes Ctrl+C. Do not leave abandoned work queued.
                for job in jobs:
                    self._cancel(job)
                raise

    def reset(self, session_id: str) -> bool:
        """Forget a session and settle its unfinished requests. Returns False if it was unknown."""
        with self._changed:
            self._expire_sessions()
            session = self._sessions.pop(session_id, None)
            if session is None:
                return False
            session.was_reset = True
            for job in list(session.pending):
                self._fail_reset(job)
            self._changed.notify_all()
            return True

    def close(self) -> None:
        """Settle unfinished requests, forget every session and wait for running work to stop."""
        with self._changed:
            self._closed = True
            self._sessions.clear()
            for job in list(self._jobs):
                self._fail(job, "engine_closed", "The inference engine was shut down.", retryable=True)
            self._changed.notify_all()
        self._decoders.shutdown(wait=True, cancel_futures=True)
        self._dispatcher.join()

    # Admission and settlement

    def _open_session(self, session_id: str) -> _Session:
        self._expire_sessions()
        return self._sessions.setdefault(session_id, _Session(session_id))

    @contextlib.contextmanager
    def _held_session(self, session_id: str | None) -> Iterator[_Session | None]:
        if session_id is None:
            yield None
            return
        with self._changed:
            session = self._open_session(session_id)
            session.holds += 1
        try:
            yield session
        finally:
            with self._changed:
                session.holds -= 1
                session.last_used = time.monotonic()
                self._drop_if_unused(session)
                self._changed.notify_all()

    def _drop_if_unused(self, session: _Session) -> None:
        unused = not (session.turns or session.pending or session.holds)
        if unused and self._sessions.get(session.id) is session:
            del self._sessions[session.id]

    def _admit(self, job: _Job, session: _Session | None) -> None:
        if session is not None:
            job.session = session
            session.pending.append(job)
            session.last_used = time.monotonic()
        self._jobs.append(job)
        job.decoding = self._decoders.submit(self._decode, job)

    def _admit_when_free(self, job: _Job, session: _Session | None) -> None:
        with self._changed:
            while True:
                if self._closed:
                    raise RuntimeError("The inference engine is closed")
                if session is not None and session.was_reset:
                    self._fail_reset(job)
                    return
                if len(self._jobs) < self._config.queue_capacity:
                    self._admit(job, session)
                    return
                self._changed.wait(_POLL_SECONDS)

    @staticmethod
    def _wait(job: _Job) -> TranslationResult:
        while True:
            try:
                return job.future.result(_POLL_SECONDS)
            except TimeoutError:
                continue

    def _fail_reset(self, job: _Job) -> None:
        self._fail(job, "session_reset", "The session was reset before this request finished.")

    def _cancel(self, job: _Job) -> bool:
        with self._changed:
            return self._fail(job, "cancelled", "The request was cancelled.")

    def _fail(self, job: _Job, code: str, message: str, *, retryable: bool = False) -> bool:
        return self._settle(job, error=InferenceError(code, message, retryable))

    def _settle(
        self,
        job: _Job,
        *,
        text: str | None = None,
        error: InferenceError | None = None,
        history_turns: int | None = None,
    ) -> bool:
        """Record the only outcome of a job. Call with the lock held."""
        if job.future.done():
            return False
        clip, job.clip = job.clip, None  # Release pixels once nothing else needs them.
        if job.decoding is not None:
            job.decoding.cancel()  # No effect once decoding has started.
        if job in self._jobs:
            self._jobs.remove(job)
        if job.session is not None:
            job.session.pending.remove(job)
            job.session.last_used = time.monotonic()
            if error is None:
                job.session.turns.append(Turn(clip, text))
            self._drop_if_unused(job.session)
        job.future.set_result(
            TranslationResult(
                request_id=job.request_id,
                input_index=job.index,
                backend=self._backend.name,
                elapsed_ms=round((time.perf_counter() - job.started) * 1000),
                text=text,
                error=error,
                media=clip.metadata if error is None else None,
                history_turns=history_turns,
            )
        )
        self._changed.notify_all()
        return True

    def _expire_sessions(self) -> float | None:
        """Forget idle sessions. Returns seconds until the next expiry, or None."""
        now, remaining = time.monotonic(), []
        for session_id, session in list(self._sessions.items()):
            if session.pending or session.holds:
                continue
            left = session.last_used + self._config.session_ttl_seconds - now
            if left <= 0:
                del self._sessions[session_id]
            else:
                remaining.append(left)
        return min(remaining, default=None)

    # Worker threads

    def _decode(self, job: _Job) -> None:
        if job.future.done():
            return
        session_id = job.session.id if job.session is not None else None
        try:
            clip = prepare_clip(job.path, job.options, session_id=session_id, should_stop=job.future.done)
        except InferenceInputError as error:
            with self._changed:
                self._fail(job, error.code, str(error))
            return
        with self._changed:
            if not job.future.done():
                job.clip = clip
                self._changed.notify_all()

    def _dispatch(self) -> None:
        while True:
            with self._changed:
                while not (batch := self._next_batch()):
                    if self._closed:
                        return
                    # Wake for the next expiry so idle video frames do not linger in memory.
                    timeout = self._expire_sessions()
                    self._changed.wait(None if timeout is None else min(timeout, threading.TIMEOUT_MAX))
                options = batch[0][0].options
                for job, _ in batch:
                    job.running = True
            self._run_batch(batch, options)
            del batch

    def _next_batch(self) -> list[tuple[_Job, PreparedClip]]:
        """Pick the oldest ready clip, then others that fit with it. Call with the lock held.

        Clips in a batch share options. A session contributes only its oldest
        unfinished turn, because the next turn needs that turn's text as context.
        """
        batch: list[tuple[_Job, PreparedClip]] = []
        frames = 0
        retained = sum(session.bytes for session in self._sessions.values())
        for job in list(self._jobs):
            if len(batch) == self._config.max_batch_clips:
                break
            session = job.session
            if job.clip is None or (session is not None and session.pending[0] is not job):
                continue
            if batch and job.options != batch[0][0].options:
                continue
            cost = job.clip.metadata.sampled_frames + (session.frames if session else 0)
            if cost // 2 * VISUAL_TOKENS_PER_PAIR > self._config.max_context_visual_tokens:
                self._fail(
                    job,
                    "context_exceeded",
                    "This clip and its session history exceed the configured context. Reset the session to continue.",
                )
                continue
            if batch and frames + cost > self._config.max_batch_frames:
                continue
            if session is not None:
                if retained + job.clip.frames.nbytes > self._config.max_history_bytes:
                    self._fail(
                        job,
                        "session_storage_full",
                        "Session history storage is full. Reset a session or try again later.",
                        retryable=True,
                    )
                    continue
                retained += job.clip.frames.nbytes
            frames += cost
            batch.append((job, replace(job.clip, history=tuple(session.turns) if session else ())))
        return batch

    def _run_batch(self, batch: list[tuple[_Job, PreparedClip]], options: TranslateOptions) -> None:
        clips = [clip for _, clip in batch]
        outcomes: list[str | InferenceError]
        try:
            if hasattr(self._backend, "translate_batch"):
                outcomes = list(self._backend.translate_batch(clips, options))
                if len(outcomes) != len(clips):
                    raise ValueError("translate_batch must return one text per clip")
            else:
                outcomes = [self._run_one(clip, options) for clip in clips]
        except Exception as error:
            outcomes = [_backend_error(error)] * len(clips)
        with self._changed:
            for (job, clip), outcome in zip(batch, outcomes):
                if isinstance(outcome, str):
                    self._settle(job, text=outcome, history_turns=len(clip.history))
                elif isinstance(outcome, InferenceError):
                    self._settle(job, error=outcome)
                else:
                    self._settle(job, error=_backend_error(TypeError("backend text must be a string")))

    def _run_one(self, clip: PreparedClip, options: TranslateOptions) -> str | InferenceError:
        try:
            return self._backend.translate(clip, options)
        except Exception as error:
            return _backend_error(error)


def _check_session_id(session_id: str | None) -> None:
    if session_id is not None and (not isinstance(session_id, str) or not session_id):
        raise ValueError("session_id must be a non-empty string or None")


def _backend_error(error: Exception) -> InferenceError:
    if isinstance(error, BackendUnavailableError):
        return InferenceError("backend_unavailable", str(error))
    # The original message may hold paths or request content, so it is not reported.
    return InferenceError("backend_failed", "The inference backend failed while processing this clip.", True)
