"""Upload page checks with synthetic clips. Needs Gradio, unlike the other tests."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import gradio as gr
    import httpx
    from gradio_client import Client, handle_file
except ImportError as error:
    raise unittest.SkipTest("Gradio is not installed") from error

from app.demo import Demo, DemoConfig, launch_options
from inference import EngineConfig, InferenceEngine
from inference.__main__ import main as cli_main
from inference.fixture import generate_fixture
from tests.test_engine import WAIT, GatedBackend, RecordingBackend

REPO = Path(__file__).resolve().parents[1]
FILES, RUN, CANCEL, STATUS, OUTPUT, ERRORS = range(6)


class DemoTestCase(unittest.IsolatedAsyncioTestCase):
    """Calls the page's event handlers directly, with real files and decoding."""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.root, self.source = Path(folder.name, "uploads").resolve(), Path(folder.name)
        self.root.mkdir()
        self.backend = RecordingBackend()
        self.start(self.backend)

    def start(self, backend, config: DemoConfig = DemoConfig(), **engine) -> None:
        self.engine = InferenceEngine(backend, EngineConfig(**engine))
        self.demo = Demo(self.engine, config, self.root)
        self.addCleanup(self.engine.close)
        self.addCleanup(self.demo.close)
        if isinstance(backend, GatedBackend):
            self.addCleanup(backend.release.release, 1000)  # Runs first, so nothing waits on it.

    def upload(self, name: str = "clip.mp4", content: bytes | None = None, *, shared: str | None = None) -> str:
        """Place a file where Gradio would, in a folder named after its content."""
        folder = self.root / (shared or f"hash-{len(list(self.root.iterdir()))}")
        folder.mkdir(exist_ok=True)
        if content is None:
            generate_fixture(folder / name)
        else:
            (folder / name).write_bytes(content)
        return str(folder / name)

    async def run_page(self, paths, remember: bool = False, visitor: str = "a") -> list[tuple]:
        return [view async for view in self.demo.run(paths, remember, request(visitor))]

    def stored(self) -> list[Path]:
        return [path for path in self.root.rglob("*") if path.is_file()]

    async def until(self, condition) -> None:
        deadline = time.monotonic() + WAIT
        while not condition():
            if time.monotonic() > deadline:
                self.fail("condition was not reached")
            await asyncio.sleep(0.005)


def request(visitor: str) -> SimpleNamespace:
    return SimpleNamespace(session_hash=visitor)


class CleanupTests(DemoTestCase):
    async def test_uploads_are_deleted_after_success_and_failure(self) -> None:
        paths = [self.upload(), self.upload("bad.mp4", b"not a video")]
        final = (await self.run_page(paths))[-1]
        self.assertEqual(final[OUTPUT], "Video 1: None:1")
        self.assertEqual(final[ERRORS], "Video 2: The submitted video could not be decoded.")
        self.assertIn("1 of 2 videos succeeded", final[STATUS])
        self.assertIsNone(final[FILES])
        await self.until(lambda: not self.stored())

    async def test_cancel_settles_the_run_and_deletes_its_uploads(self) -> None:
        self.start(backend := GatedBackend())
        run = asyncio.create_task(self.run_page([self.upload(), self.upload()]))
        await asyncio.to_thread(backend.wait_entered)
        await self.demo.cancel(request("someone else"))
        await asyncio.sleep(0.05)
        self.assertFalse(run.done())
        await self.demo.cancel(request("a"))
        views = await asyncio.wait_for(run, WAIT)  # The backend is still blocked.
        self.assertEqual(views[-1][ERRORS].count("The request was cancelled."), 2)
        self.assertEqual(views[-1][OUTPUT], "")
        self.assertTrue(views[0][CANCEL]["interactive"])
        self.assertFalse(views[-1][CANCEL]["interactive"])
        await self.until(lambda: not self.stored())

    async def test_cancel_while_decoding_deletes_the_file_once_it_is_closed(self) -> None:
        decoding = threading.Event()

        def prepare(path, options, *, session_id=None, should_stop=None):
            with open(path, "rb"):  # Windows refuses to delete an open file.
                decoding.set()
                while not should_stop():
                    time.sleep(0.005)
                time.sleep(0.2)
            raise OSError

        with mock.patch("inference.engine.prepare_clip", side_effect=prepare):
            run = asyncio.create_task(self.run_page([self.upload()]))
            await asyncio.to_thread(decoding.wait, WAIT)
            await self.demo.cancel(request("a"))
            await asyncio.wait_for(run, WAIT)
            await self.until(lambda: not self.stored())

    async def test_closing_the_tab_cancels_work_and_deletes_waiting_uploads(self) -> None:
        self.start(backend := GatedBackend())
        run = asyncio.create_task(self.run_page([self.upload()], remember=True))
        await asyncio.to_thread(backend.wait_entered)
        await self.demo.receive([self.upload("waiting.mp4")], request("a"))
        await self.demo.leave(request("a"))
        await asyncio.wait_for(run, WAIT)
        await self.until(lambda: not self.stored())
        self.assertEqual((self.engine.pending, self.engine._sessions, self.demo._visitors), (0, {}, {}))

    async def test_stopping_the_generator_early_still_cleans_up(self) -> None:
        self.start(backend := GatedBackend())
        run = self.demo.run([self.upload()], False, request("a"))
        await anext(run)
        await asyncio.to_thread(backend.wait_entered)
        await run.aclose()
        self.assertEqual(self.engine.pending, 0)
        await self.until(lambda: not self.stored())

    async def test_removing_files_from_the_page_deletes_only_those(self) -> None:
        kept, dropped = await self.demo.receive([self.upload("kept.mp4"), self.upload("dropped.mp4")], request("a"))
        (other,) = await self.demo.receive([self.upload("other.mp4")], request("b"))
        await self.demo.drop_upload(deleted(dropped), request("a"))
        await self.demo.drop_upload(deleted(other), request("a"))
        await self.until(lambda: {path.name for path in self.stored()} == {"kept.mp4", "other.mp4"})
        await self.demo.drop_uploads(request("a"))
        await self.until(lambda: self.stored() == [Path(other)])

    async def test_identical_uploads_from_two_visitors_do_not_share_a_file(self) -> None:
        (first,) = await self.demo.receive([self.upload(shared="same")], request("a"))
        (second,) = await self.demo.receive([self.upload(shared="same")], request("b"))
        self.assertTrue((await self.run_page([first], visitor="a"))[-1][OUTPUT])
        await self.until(lambda: self.stored() == [Path(second)])
        self.assertTrue((await self.run_page([second], visitor="b"))[-1][OUTPUT])

    async def test_a_visitor_cannot_use_another_visitors_upload(self) -> None:
        (theirs,) = await self.demo.receive([self.upload()], request("b"))
        final = (await self.run_page([theirs], visitor="a"))[-1]
        self.assertEqual(final[ERRORS], "The submitted video file is unavailable.")
        self.assertTrue(Path(theirs).is_file())


class ConversationTests(DemoTestCase):
    async def test_context_is_opt_in_per_visitor_and_cleared_by_reset(self) -> None:
        async def turn(visitor: str, remember: bool = True) -> str:
            return (await self.run_page([self.upload()], remember, visitor))[-1][STATUS]

        self.assertNotIn("context", await turn("a"))
        self.assertIn("Used 1 earlier video as context", await turn("a"))
        self.assertNotIn("context", await turn("b"))
        self.assertNotIn("context", await turn("a", remember=False))
        await self.demo.reset(request("a"))
        self.assertNotIn("context", await turn("a"))
        self.assertIn("Used 1 earlier video as context", await turn("b"))

    async def test_reset_during_a_run_leaves_a_clear_page(self) -> None:
        self.start(backend := GatedBackend())
        run = asyncio.create_task(self.run_page([self.upload()], remember=True))
        await asyncio.to_thread(backend.wait_entered)
        cleared = await self.demo.reset(request("a"))
        self.assertEqual((await asyncio.wait_for(run, WAIT))[-1], cleared)
        self.assertEqual((cleared[OUTPUT], cleared[ERRORS], cleared[FILES]), ("", "", None))
        backend.release.release(1000)
        await self.until(lambda: not self.stored())
        self.assertEqual(self.engine._sessions, {})


class LimitTests(DemoTestCase):
    async def test_media_limits_are_reported_and_cleaned_up(self) -> None:
        # The fixture has 12 frames over 1.1 seconds.
        for config, message in (
            (DemoConfig(max_duration_seconds=0.5), "duration limit"),
            (DemoConfig(max_decoded_frames=5), "decoded-frame limit"),
            (DemoConfig(max_upload_bytes=10), "byte limit"),
        ):
            with self.subTest(message):
                self.start(RecordingBackend(), config)
                final = (await self.run_page([self.upload()]))[-1]
                self.assertIn(message, final[ERRORS])
                await self.until(lambda: not self.stored())

    async def test_clip_count_is_checked_without_losing_the_files(self) -> None:
        self.start(RecordingBackend(), DemoConfig(max_clips=1))
        (none,) = await self.run_page([])
        self.assertIn("Choose at least one video", none[STATUS])
        (many,) = await self.run_page([self.upload(), self.upload()])
        self.assertIn("Choose up to 1 videos", many[STATUS])
        self.assertEqual(len(self.stored()), 2)
        self.assertEqual(self.backend.batches, [])

    async def test_full_queue_is_shown_as_an_error(self) -> None:
        self.start(backend := GatedBackend(), queue_capacity=1)
        run = asyncio.create_task(self.run_page([self.upload(), self.upload()]))
        await asyncio.to_thread(backend.wait_entered)
        backend.release.release(1000)
        final = (await asyncio.wait_for(run, WAIT))[-1]
        self.assertEqual(final[OUTPUT], "Video 1: None:1")
        self.assertIn("Video 2: The inference queue is full", final[ERRORS])

    async def test_queue_state_is_shown_while_waiting(self) -> None:
        self.start(backend := GatedBackend(), max_batch_clips=1)
        run = asyncio.create_task(self.run_page([self.upload(), self.upload()]))
        await asyncio.to_thread(backend.wait_entered)
        await asyncio.sleep(0.5)  # At least one more page update.
        backend.release.release(1000)
        views = await asyncio.wait_for(run, WAIT)
        self.assertTrue(any("1 queued, 1 running, 0 finished" in view[STATUS] for view in views))
        self.assertTrue(any("Queue: 2 videos from all visitors" in view[STATUS] for view in views))


class ServerTests(unittest.TestCase):
    """Uploads through a running page, as a browser does."""

    @classmethod
    def setUpClass(cls) -> None:
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.addClassCleanup(folder.cleanup)
        cls.source, cls.root = Path(folder.name), Path(folder.name, "uploads").resolve()
        cls.root.mkdir()
        environment = mock.patch.dict(os.environ, {"GRADIO_TEMP_DIR": str(cls.root)})
        environment.start()
        cls.addClassCleanup(environment.stop)
        cls.logs = io.StringIO()
        config = DemoConfig(max_upload_bytes=100_000)
        engine = InferenceEngine("mock")
        cls.addClassCleanup(engine.close)
        demo = Demo(engine, config, cls.root)
        cls.addClassCleanup(demo.close)
        cls.page = demo.build()
        with contextlib.redirect_stdout(cls.logs), contextlib.redirect_stderr(cls.logs):
            _, cls.url, _ = cls.page.launch(prevent_thread_lock=True, quiet=True, **launch_options(config))
        cls.addClassCleanup(cls.page.close, verbose=False)

    def test_page_and_cli_agree_on_the_same_files(self) -> None:
        good = generate_fixture(self.source / "private-name.mp4", frames=11)
        bad = self.source / "private-bad.mp4"
        bad.write_bytes(b"not a video")
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            cli_main(["--backend", "mock", str(good), str(bad)])
        first, second = json.loads(printed.getvalue())

        with contextlib.redirect_stdout(self.logs), contextlib.redirect_stderr(self.logs):
            client = Client(self.url, verbose=False, analytics_enabled=False)
            # The client leaves buttons out of the result.
            *_, output, errors = client.predict([handle_file(good), handle_file(bad)], False, api_name="/run")
        self.assertEqual(output, f"Video 1: {first['text']}")
        self.assertEqual(errors, f"Video 2: {second['error']['message']}")
        self.assertIn("[MOCK]", output)
        deadline = time.monotonic() + WAIT
        while any(path.stat().st_size for path in self.root.rglob("*") if path.is_file()):
            self.assertLess(time.monotonic(), deadline, "uploads were not deleted")
            time.sleep(0.02)
        for private in ("private-name", "private-bad", "[MOCK]"):
            self.assertNotIn(private, self.logs.getvalue())

    def test_oversized_upload_is_refused_by_the_server(self) -> None:
        files = {"files": ("big.mp4", b"\0" * 100_001)}
        response = httpx.post(f"{self.url}gradio_api/upload", files=files, timeout=WAIT)
        self.assertEqual(response.status_code, 413)
        self.assertFalse([path for path in self.root.rglob("*") if path.is_file() and path.stat().st_size > 1000])

    def test_page_is_labelled_and_keeps_nothing_in_the_browser_or_cloud(self) -> None:
        config = self.page.get_config_file()
        text = json.dumps(config["components"])
        self.assertIn("Mock mode", text)
        self.assertIn("Mock output (not a translation)", text)
        self.assertFalse(config["analytics_enabled"])
        self.assertFalse(config["run_history"])
        self.assertIsNone(self.page.share_url)


class SpaceTests(unittest.TestCase):
    def test_staged_space_matches_the_installed_gradio_and_starts(self) -> None:
        settings = dict(re.findall(r"^(\w+): (.+)$", (REPO / "app/README.md").read_text("utf-8"), re.M))
        self.assertEqual((settings["sdk"], settings["sdk_version"]), ("gradio", gr.__version__))
        with tempfile.TemporaryDirectory() as folder:
            for name in ("app", "inference"):
                shutil.copytree(REPO / name, Path(folder, name), ignore=shutil.ignore_patterns("__pycache__"))
            # Build the page but stop before serving it.
            script = (
                "import runpy, gradio as gr\n"
                "gr.Blocks.launch = lambda self, **options: print('launched', options['max_file_size'])\n"
                f"runpy.run_path({settings['app_file']!r}, run_name='__main__')\n"
            )
            done = subprocess.run(
                [sys.executable, "-B", "-c", script], cwd=folder, capture_output=True, text=True, timeout=60
            )
        self.assertEqual(done.stdout.strip(), "launched 50000000", done.stderr)


def deleted(path: str) -> SimpleNamespace:
    return SimpleNamespace(file=SimpleNamespace(path=path))


if __name__ == "__main__":
    unittest.main()
