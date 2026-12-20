"""Scheduling, batching and session checks with fake backends and synthetic clips."""

from __future__ import annotations

import contextlib
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from inference import EngineConfig, InferenceEngine, reset_session, translate
from inference.errors import InferenceInputError
from inference.fixture import generate_fixture
from inference.types import MediaMetadata, PreparedClip, TranslateOptions

WAIT = 10  # Seconds before a stuck test fails. Nothing here should take this long.


def fake_clip(name: str, frames: int = 2, session_id: str | None = None) -> PreparedClip:
    stamps = [index / 10 for index in range(frames)]
    metadata = MediaMetadata(frames, frames, list(range(frames)), stamps, 320, 180)
    return PreparedClip(np.zeros((frames, 4, 4, 3), np.uint8), metadata, session_id)


class RecordingBackend:
    """Returns numbered text and remembers the context it received."""

    name = "recording"

    def __init__(self) -> None:
        self.batches: list[list[tuple[str | None, int, tuple[str, ...]]]] = []

    def translate(self, clip, options):  # Required by the protocol, unused when batching exists.
        raise AssertionError("translate_batch should be preferred")

    def translate_batch(self, clips, options):
        self.batches.append(
            [(clip.session_id, clip.metadata.source_frames, tuple(t.text for t in clip.history)) for clip in clips]
        )
        return [f"{clip.session_id}:{len(clip.history) + 1}" for clip in clips]


class GatedBackend(RecordingBackend):
    """Blocks inside each batch until the test releases it."""

    def __init__(self) -> None:
        super().__init__()
        self.entered, self.release = threading.Semaphore(0), threading.Semaphore(0)

    def translate_batch(self, clips, options):
        self.entered.release()
        if not self.release.acquire(timeout=WAIT):
            raise TimeoutError
        return super().translate_batch(clips, options)

    def wait_entered(self) -> None:
        if not self.entered.acquire(timeout=WAIT):
            raise AssertionError("the backend was never called")


class EngineTestCase(unittest.TestCase):
    """Replaces decoding: a clip named ``a-6`` becomes six frames, ``bad`` fails."""

    def setUp(self) -> None:
        patcher = mock.patch("inference.engine.prepare_clip", side_effect=self.prepare)
        patcher.start()
        self.addCleanup(patcher.stop)

    def prepare(self, path, options, *, session_id=None, should_stop=None):
        name = str(path)
        if name.startswith("bad"):
            raise InferenceInputError("corrupt_video", "The submitted video could not be decoded.")
        return fake_clip(name, int(name.partition("-")[2] or 2), session_id)

    @contextlib.contextmanager
    def gated(self, **config):
        backend = GatedBackend()
        with InferenceEngine(backend, EngineConfig(**config)) as engine:
            try:
                yield engine, backend
            finally:
                backend.release.release(1000)

    def until(self, condition) -> None:
        deadline = time.monotonic() + WAIT
        while not condition():
            if time.monotonic() > deadline:
                self.fail("condition was not reached")
            time.sleep(0.002)

    def until_decoded(self, engine: InferenceEngine, count: int) -> None:
        self.until(lambda: sum(job.clip is not None for job in list(engine._jobs)) >= count)


class SessionTests(EngineTestCase):
    def test_calls_are_stateless_without_a_session(self) -> None:
        backend = RecordingBackend()
        with InferenceEngine(backend) as engine:
            results = engine.translate(["a", "b"]) + engine.translate(["c"])
            self.assertEqual(engine._sessions, {})
        self.assertEqual([result.history_turns for result in results], [0, 0, 0])

    def test_two_simultaneous_sessions_keep_separate_ordered_history(self) -> None:
        backend, barrier, outputs = RecordingBackend(), threading.Barrier(2), {}
        with InferenceEngine(backend) as engine:

            def talk(session_id: str) -> None:
                barrier.wait(WAIT)
                outputs[session_id] = [
                    result.text
                    for _ in range(10)
                    for result in engine.translate(["x", "y"], session_id=session_id)
                ]

            threads = [threading.Thread(target=talk, args=(name,)) for name in ("red", "blue")]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(WAIT)
        for name in ("red", "blue"):
            expected = [f"{name}:{turn}" for turn in range(1, 21)]
            self.assertEqual(outputs[name], expected)
            seen = [history for batch in backend.batches for sid, _, history in batch if sid == name]
            self.assertEqual(seen, [tuple(expected[:turn]) for turn in range(20)])

    def test_history_keeps_visual_context_and_timestamps(self) -> None:
        received = []

        class Backend:
            name = "context"

            def translate(self, clip, options):
                received.append(clip)
                return "text"

        with InferenceEngine(Backend()) as engine:
            engine.translate(["first-6", "second-4"], session_id="s")
        (turn,) = received[1].history
        self.assertEqual(turn.clip.frames.shape[0], 6)
        self.assertEqual(turn.clip.metadata.timestamps_seconds, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
        self.assertEqual((turn.clip.metadata.source_width, turn.clip.metadata.source_height), (320, 180))

    def test_failed_turn_is_left_out_of_history(self) -> None:
        with InferenceEngine(RecordingBackend()) as engine:
            results = engine.translate(["a", "bad", "b"], session_id="s")
        self.assertEqual([result.text for result in results], ["s:1", None, "s:2"])
        self.assertEqual(results[1].error.code, "corrupt_video")

    def test_reset_during_pending_request_discards_the_late_result(self) -> None:
        with self.gated() as (engine, backend):
            running = engine.submit("a", session_id="s")
            backend.wait_entered()
            queued = engine.submit("b", session_id="s")
            other = engine.submit("c", session_id="other")
            self.assertTrue(engine.reset("s"))
            # Both settle at once, while the backend is still working on the first.
            self.assertEqual(running.result(WAIT).error.code, "session_reset")
            self.assertEqual(queued.result(WAIT).error.code, "session_reset")
            fresh = engine.submit("d", session_id="s")
            backend.release.release(1000)
            self.assertEqual(other.result(WAIT).text, "other:1")
            self.assertEqual(fresh.result(WAIT).text, "s:1")
            self.assertEqual(running.result().error.code, "session_reset")
            self.assertEqual([turn.text for turn in engine._sessions["s"].turns], ["s:1"])

    def test_late_result_does_not_recreate_a_reset_session(self) -> None:
        with self.gated() as (engine, backend):
            engine.submit("a", session_id="s")
            backend.wait_entered()
            engine.reset("s")
            backend.release.release(1000)
            engine.submit("after").result(WAIT)  # The single dispatcher has finished the late batch.
            self.assertNotIn("s", engine._sessions)
            self.assertFalse(engine.reset("s"))

    def test_reset_stops_a_call_that_is_still_queueing_clips(self) -> None:
        with self.gated(queue_capacity=1) as (engine, backend):
            results = []
            call = threading.Thread(target=lambda: results.extend(engine.translate(["a"] * 4, session_id="s")))
            call.start()
            backend.wait_entered()
            self.assertTrue(engine.reset("s"))
            call.join(WAIT)
            self.assertEqual([result.error.code for result in results], ["session_reset"] * 4)
            self.assertEqual(engine._sessions, {})

    def test_idle_session_expires_and_its_frames_are_released(self) -> None:
        with InferenceEngine(RecordingBackend(), EngineConfig(session_ttl_seconds=0.05)) as engine:
            self.assertEqual(engine.translate(["a"], session_id="s")[0].text, "s:1")
            self.until(lambda: not engine._sessions)  # Without any further request.
            result = engine.translate(["b"], session_id="s")[0]
        self.assertEqual((result.text, result.history_turns), ("s:1", 0))

    def test_session_does_not_expire_while_a_request_is_pending(self) -> None:
        with self.gated(session_ttl_seconds=0.05) as (engine, backend):
            first = engine.submit("a", session_id="s")
            backend.wait_entered()
            time.sleep(0.15)
            second = engine.submit("b", session_id="s")  # Submitting also sweeps expired sessions.
            backend.release.release(1000)
            self.assertEqual([first.result(WAIT).text, second.result(WAIT).text], ["s:1", "s:2"])

    def test_history_over_the_context_limit_is_an_error_not_truncation(self) -> None:
        # Four frames are two pairs, so each clip costs 98 visual tokens.
        with InferenceEngine(RecordingBackend(), EngineConfig(max_context_visual_tokens=196)) as engine:
            results = engine.translate(["a-4", "b-4", "c-4"], session_id="s")
            self.assertEqual([result.text for result in results], ["s:1", "s:2", None])
            self.assertEqual(results[2].error.code, "context_exceeded")
            self.assertFalse(results[2].error.retryable)
            self.assertEqual(len(engine._sessions["s"].turns), 2)
            self.assertEqual(engine.translate(["d-4"], session_id="t")[0].text, "t:1")
            engine.reset("s")
            self.assertEqual(engine.translate(["c-4"], session_id="s")[0].text, "s:1")

    def test_history_storage_is_bounded_across_sessions(self) -> None:
        size = fake_clip("a").frames.nbytes
        with InferenceEngine(RecordingBackend(), EngineConfig(max_history_bytes=2 * size)) as engine:
            engine.translate(["a"], session_id="one")
            engine.translate(["a"], session_id="two")
            full = engine.translate(["a"], session_id="three")[0]
            self.assertEqual((full.error.code, full.error.retryable), ("session_storage_full", True))
            self.assertTrue(engine.translate(["a"])[0].ok)  # Stateless requests retain nothing.
            engine.reset("one")
            self.assertEqual(engine.translate(["a"], session_id="three")[0].text, "three:1")

    def test_invalid_session_id_is_rejected(self) -> None:
        with InferenceEngine() as engine:
            for value in ("", 5):
                with self.assertRaises(ValueError):
                    engine.submit("a", session_id=value)


class SchedulingTests(EngineTestCase):
    def test_clips_decode_concurrently_and_results_keep_input_order(self) -> None:
        second_done, order = threading.Event(), []

        def prepare(path, options, *, session_id=None, should_stop=None):
            if path == "slow-2" and not second_done.wait(WAIT):  # Deadlocks unless decoding overlaps.
                raise AssertionError("decoding was not concurrent")
            return self.prepare(path, options, session_id=session_id)

        class Backend:
            name = "order"

            def translate(self, clip, options):
                order.append(clip.metadata.source_frames)
                second_done.set()
                return str(clip.metadata.source_frames)

        with mock.patch("inference.engine.prepare_clip", side_effect=prepare), InferenceEngine(Backend()) as engine:
            results = engine.translate(["slow-2", "fast-4"])
        self.assertEqual(order, [4, 2])
        self.assertEqual([result.text for result in results], ["2", "4"])
        self.assertEqual([result.input_index for result in results], [0, 1])

    def test_session_turns_stay_ordered_when_decoding_finishes_out_of_order(self) -> None:
        second_done = threading.Event()

        def prepare(path, options, *, session_id=None, should_stop=None):
            if path == "slow-2":
                second_done.wait(WAIT)
            else:
                second_done.set()
            return self.prepare(path, options, session_id=session_id)

        backend = RecordingBackend()
        with mock.patch("inference.engine.prepare_clip", side_effect=prepare), InferenceEngine(backend) as engine:
            engine.translate(["slow-2", "fast-4"], session_id="s")
        self.assertEqual(backend.batches, [[("s", 2, ())], [("s", 4, ("s:1",))]])

    def test_full_queue_is_reported_and_recovers(self) -> None:
        with self.gated(queue_capacity=2) as (engine, backend):
            accepted = [engine.submit("a"), engine.submit("b")]
            refused = engine.submit("c", session_id="s")
            self.assertTrue(refused.done())
            self.assertEqual((refused.result().error.code, refused.result().error.retryable), ("queue_full", True))
            self.assertEqual(engine._sessions, {})
            backend.release.release(1000)
            self.assertTrue(all(ticket.result(WAIT).ok for ticket in accepted))
            self.assertTrue(engine.submit("c").result(WAIT).ok)

    def test_translate_waits_for_space_when_given_more_clips_than_the_queue_holds(self) -> None:
        with InferenceEngine(RecordingBackend(), EngineConfig(queue_capacity=2)) as engine:
            results = engine.translate([f"c-{2 * n}" for n in range(1, 11)])
        self.assertEqual([result.media.source_frames for result in results], list(range(2, 21, 2)))

    def test_cancel_queued_and_running_requests(self) -> None:
        with self.gated() as (engine, backend):
            running = engine.submit("a", session_id="s")
            backend.wait_entered()
            queued, last = engine.submit("b", session_id="s"), engine.submit("c", session_id="s")
            self.assertTrue(queued.cancel())
            self.assertTrue(running.cancel())
            self.assertFalse(running.cancel())
            self.assertEqual(running.result().error.code, "cancelled")
            self.assertEqual(queued.result().error.code, "cancelled")
            backend.release.release(1000)
            self.assertEqual((last.result(WAIT).text, last.result().history_turns), ("s:1", 0))
            self.assertFalse(last.cancel())

    def test_cancel_stops_decoding(self) -> None:
        decoding, stopped = threading.Event(), threading.Event()

        def prepare(path, options, *, session_id=None, should_stop=None):
            decoding.set()
            self.until(should_stop)
            stopped.set()
            raise InferenceInputError("cancelled", "")

        with mock.patch("inference.engine.prepare_clip", side_effect=prepare), InferenceEngine() as engine:
            ticket = engine.submit("a")
            self.assertTrue(decoding.wait(WAIT))
            ticket.cancel()
            self.assertTrue(stopped.wait(WAIT))

    def test_ticket_reports_progress_and_when_its_file_is_free(self) -> None:
        decoding, finish = threading.Event(), threading.Event()

        def prepare(path, options, *, session_id=None, should_stop=None):
            if path == "held":
                decoding.set()
                finish.wait(WAIT)
            return self.prepare(path, options)

        with mock.patch("inference.engine.prepare_clip", side_effect=prepare):
            with self.gated(decode_workers=1) as (engine, backend):
                running = engine.submit("a")
                backend.wait_entered()
                held, waiting = engine.submit("held"), engine.submit("b")
                self.assertTrue(decoding.wait(WAIT))
                self.assertEqual([running.state, held.state, engine.pending], ["running", "queued", 3])
                held.cancel()
                waiting.cancel()
                self.assertEqual((held.state, engine.pending), ("finished", 1))
                self.assertFalse(held.file_released())  # Its decoder is still using the file.
                self.assertTrue(waiting.file_released())  # Never started.
                finish.set()
                self.until(held.file_released)

    def test_close_settles_unfinished_requests(self) -> None:
        with self.gated() as (engine, backend):
            tickets = [engine.submit("a", session_id="s"), engine.submit("b", session_id="s")]
            backend.wait_entered()
            closing = threading.Thread(target=engine.close)
            closing.start()
            # Settled while the backend is still busy with the first clip.
            codes = [ticket.result(WAIT).error.code for ticket in tickets]
            self.assertEqual(codes, ["engine_closed"] * 2)
            backend.release.release(1000)
            closing.join(WAIT)
            self.assertFalse(closing.is_alive())
            with self.assertRaises(RuntimeError):
                engine.submit("c")


class BatchingTests(EngineTestCase):
    def queue_behind_first(self, engine, backend, requests):
        """Hold the backend on one clip while the rest decode, then let everything run."""
        first = engine.submit("first")
        backend.wait_entered()
        tickets = [engine.submit(name, **extra) for name, extra in requests]
        self.until_decoded(engine, len(tickets) + 1)
        backend.release.release(1000)
        results = [ticket.result(WAIT) for ticket in (first, *tickets)]
        self.assertTrue(all(result.ok for result in results))
        return [[frames for _, frames, _ in batch] for batch in backend.batches[1:]]

    def test_ready_clips_are_grouped_up_to_the_clip_limit(self) -> None:
        with self.gated(max_batch_clips=3) as (engine, backend):
            sizes = self.queue_behind_first(engine, backend, [(f"c-{n}", {}) for n in (2, 4, 6, 8)])
        self.assertEqual(sizes, [[2, 4, 6], [8]])

    def test_frame_limit_skips_large_clips_without_starving_them(self) -> None:
        with self.gated(max_batch_frames=8) as (engine, backend):
            sizes = self.queue_behind_first(engine, backend, [(f"c-{n}", {}) for n in (6, 32, 2, 4)])
        self.assertEqual(sizes, [[6, 2], [32], [4]])

    def test_different_options_are_not_mixed(self) -> None:
        strict = {"options": TranslateOptions(max_decoded_frames=50)}
        with self.gated() as (engine, backend):
            sizes = self.queue_behind_first(engine, backend, [("c-2", {}), ("c-4", strict), ("c-6", {})])
        self.assertEqual(sizes, [[2, 6], [4]])

    def test_one_turn_per_session_in_a_batch(self) -> None:
        s, t = {"session_id": "s"}, {"session_id": "t"}
        with self.gated() as (engine, backend):
            sizes = self.queue_behind_first(engine, backend, [("c-2", s), ("c-4", s), ("c-6", t)])
        self.assertEqual(sizes, [[2, 6], [4]])

    def test_batch_failures_are_reported_for_every_clip(self) -> None:
        class Broken(RecordingBackend):
            def translate_batch(self, clips, options):
                raise RuntimeError("secret path")

        class Short(RecordingBackend):
            def translate_batch(self, clips, options):
                return []

        for backend in (Broken(), Short()):
            with self.subTest(backend=type(backend).__name__), InferenceEngine(backend) as engine:
                results = engine.translate(["a", "b"], session_id="s")
                self.assertEqual([result.error.code for result in results], ["backend_failed"] * 2)
                self.assertNotIn("secret", str(results))
                self.assertEqual(engine._sessions, {})


class PublicCallTests(unittest.TestCase):
    """Runs real synthetic videos through the shared ``translate`` call."""

    def setUp(self) -> None:
        self.addCleanup(reset_session, "public")
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.clip = generate_fixture(Path(folder.name) / "clip.mp4")

    def test_session_continues_between_calls_until_reset(self) -> None:
        first = translate([self.clip], session_id="public")[0]
        second = translate([self.clip], session_id="public")[0]
        self.assertEqual((first.history_turns, second.history_turns), (0, 1))
        self.assertEqual(second.text, "[MOCK] 12 of 12 frames sampled")
        self.assertEqual(translate([self.clip])[0].history_turns, 0)
        self.assertTrue(reset_session("public"))
        self.assertFalse(reset_session("public"))
        self.assertEqual(translate([self.clip], session_id="public")[0].history_turns, 0)

    def test_custom_backend_needs_its_own_engine_for_sessions(self) -> None:
        with self.assertRaises(ValueError):
            translate([self.clip], backend=RecordingBackend(), session_id="public")


if __name__ == "__main__":
    unittest.main()
