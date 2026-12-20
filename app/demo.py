"""Gradio upload page over the shared inference engine.

The page adds no translation logic. It submits clips to ``InferenceEngine``, shows
the results, and owns the uploaded files until they are deleted.

Gradio stores uploads under a hash of their content, so two visitors with the same
clip would share one file. Each upload is therefore moved into its own folder, which
can be deleted without affecting anyone else.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import AsyncIterator, Sequence
from uuid import uuid4

import gradio as gr

from inference import EngineConfig, InferenceEngine, Ticket, TranslateOptions, TranslationResult

VIDEO_TYPES = [".mp4", ".mov", ".m4v", ".webm", ".mkv", ".avi"]
_POLL_SECONDS = 0.2
_RELEASE_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class DemoConfig:
    """Limits for one visitor's request."""

    max_upload_bytes: int = 200_000_000
    max_duration_seconds: float = 60.0
    max_decoded_frames: int = 3_600
    max_clips: int = 8


@dataclass(eq=False)
class _Visitor:
    """Server-side state for one browser tab."""

    session_id: str = field(default_factory=lambda: str(uuid4()))
    uploads: set[Path] = field(default_factory=set)  # Folders waiting for a run.
    tickets: set[Ticket] = field(default_factory=set)
    resets: int = 0


class Demo:
    """Event handlers for the page. They are async, so they never run at the same time."""

    def __init__(self, engine: InferenceEngine, config: DemoConfig, upload_root: Path) -> None:
        self._engine, self._config, self._root = engine, config, upload_root
        self._options = TranslateOptions(
            max_input_bytes=config.max_upload_bytes,
            max_decoded_frames=config.max_decoded_frames,
            max_duration_seconds=config.max_duration_seconds,
        )
        self._visitors: dict[str, _Visitor] = {}
        self._cleaner = ThreadPoolExecutor(1, thread_name_prefix="s2s-cleanup")

    def close(self) -> None:
        self._cleaner.shutdown(wait=True)

    def build(self) -> gr.Blocks:
        config = self._config
        # The hourly sweep catches files sent to the server without using the page.
        with gr.Blocks(title="Sign2Speech demo", analytics_enabled=False, delete_cache=(60, 3600)) as page:
            gr.Markdown("# Sign2Speech demo")
            gr.Markdown(self._mode_text(), elem_id="mode")
            files = gr.File(
                label=f"Sign language videos, one sentence each (up to {config.max_clips})",
                file_count="multiple",
                file_types=VIDEO_TYPES,
            )
            gr.Markdown(
                f"Each video can be up to {config.max_upload_bytes / 1e6:g} MB and "
                f"{config.max_duration_seconds:g} seconds. Videos are deleted after each run."
            )
            remember = gr.Checkbox(
                label="Conversation: use my earlier videos as context", value=False, elem_id="remember"
            )
            with gr.Row():
                run = gr.Button("Run", variant="primary")
                cancel = gr.Button("Cancel", interactive=False)
                reset = gr.Button("Reset")
            status = gr.HTML(_status("Ready."), elem_id="status")
            output = gr.Textbox(
                label=self._output_label(), lines=3, interactive=False, buttons=["copy"], elem_id="output"
            )
            errors = gr.Textbox(label="Errors", lines=2, interactive=False, elem_id="errors")

            view = [files, run, cancel, status, output, errors]
            hidden = {"show_progress": "hidden", "concurrency_limit": None}
            files.upload(self.receive, files, files, api_visibility="private", **hidden)
            files.clear(self.drop_uploads, api_visibility="private", **hidden)
            files.delete(self.drop_upload, api_visibility="private", **hidden)
            run.click(
                self.run, [files, remember], view, api_name="run", api_visibility="undocumented", **hidden
            )
            cancel.click(self.cancel, api_name="cancel", api_visibility="undocumented", **hidden)
            reset.click(self.reset, None, view, api_name="reset", api_visibility="undocumented", **hidden)
            page.unload(self.leave)
        # The engine's own bounded queue decides what waits, so Gradio's stays open.
        return page.queue(default_concurrency_limit=None, api_open=False)

    # Event handlers

    async def receive(self, paths: list[str] | None, request: gr.Request) -> list[str]:
        visitor = self._visitor(request)
        return [str(path) for path in (self._claim(visitor, path) for path in paths or []) if path.is_file()]

    async def drop_upload(self, deleted: gr.DeletedFileData, request: gr.Request) -> None:
        visitor = self._visitor(request)
        self._discard(visitor, {Path(deleted.file.path).parent} & visitor.uploads)

    async def drop_uploads(self, request: gr.Request) -> None:
        visitor = self._visitor(request)
        self._discard(visitor, set(visitor.uploads))

    async def run(self, paths: list[str] | None, remember: bool, request: gr.Request) -> AsyncIterator[tuple]:
        visitor = self._visitor(request)
        if not paths:
            yield self._view("Choose at least one video first.")
            return
        if len(paths) > self._config.max_clips:
            yield self._view(f"Choose up to {self._config.max_clips} videos at a time.", files=gr.skip())
            return

        resets = visitor.resets
        clips = [self._claim(visitor, path) for path in paths]
        folders = {clip.parent for clip in clips}
        visitor.uploads -= folders  # This run now owns them.
        tickets: list[Ticket] = []
        try:
            session_id = visitor.session_id if remember else None
            for clip in clips:
                tickets.append(self._engine.submit(clip, session_id=session_id, options=self._options))
            visitor.tickets.update(tickets)
            shown = None
            while not all(ticket.done() for ticket in tickets):
                progress = self._progress(tickets)
                if progress != shown:
                    shown = progress
                    yield self._view(progress, files=gr.skip(), running=True)
                await asyncio.sleep(_POLL_SECONDS)
            if visitor.resets != resets:
                # Gradio repeats a run's last update when it ends, so it must match the reset page.
                yield self._view("Reset. Ready for a new conversation.")
                return
            yield self._finished([ticket.result() for ticket in tickets])
        finally:  # Also reached when the visitor closes the tab.
            for ticket in tickets:
                ticket.cancel()
            visitor.tickets.difference_update(tickets)
            self._discard(visitor, folders, tickets)

    async def cancel(self, request: gr.Request) -> None:
        for ticket in self._visitor(request).tickets:
            ticket.cancel()

    async def reset(self, request: gr.Request) -> tuple:
        self._forget(self._visitor(request))
        return self._view("Reset. Ready for a new conversation.")

    async def leave(self, request: gr.Request) -> None:
        visitor = self._visitors.pop(request.session_hash, None)
        if visitor is not None:
            self._forget(visitor)

    # State and files

    def _visitor(self, request: gr.Request) -> _Visitor:
        return self._visitors.setdefault(request.session_hash, _Visitor())

    def _forget(self, visitor: _Visitor) -> None:
        visitor.resets += 1
        for ticket in visitor.tickets:
            ticket.cancel()
        self._engine.reset(visitor.session_id)
        visitor.session_id = str(uuid4())
        self._discard(visitor, set(visitor.uploads))

    def _claim(self, visitor: _Visitor, path: str) -> Path:
        """Move an upload into its own folder. A missing file is reported later by the engine."""
        source = Path(path)
        if source.parent in visitor.uploads:
            return source
        folder = self._root / f"clip-{uuid4().hex}"
        folder.mkdir()
        visitor.uploads.add(folder)
        target = folder / source.name
        if not source.parent.name.startswith("clip-"):  # Never take another visitor's clip.
            try:
                os.replace(source, target)
            except OSError:
                pass
        return target

    def _discard(self, visitor: _Visitor, folders: set[Path], tickets: Sequence[Ticket] = ()) -> None:
        visitor.uploads -= folders
        if folders:
            self._cleaner.submit(_delete_when_released, folders, list(tickets))

    # Page text

    def _mode_text(self) -> str:
        if self._engine.backend_name == "mock":
            return "**Mock mode.** Results marked [MOCK] are placeholders, not translations of your video."
        return f"Backend: {self._engine.backend_name}"

    def _output_label(self) -> str:
        return "Mock output (not a translation)" if self._engine.backend_name == "mock" else "English"

    def _progress(self, tickets: Sequence[Ticket]) -> str:
        states = [ticket.state for ticket in tickets]
        parts = [f"{states.count(state)} {state}" for state in ("queued", "running", "finished")]
        return f"Your videos: {', '.join(parts)}. Queue: {_count(self._engine.pending, 'video')} from all visitors."

    def _finished(self, results: Sequence[TranslationResult]) -> tuple:
        def lines(items: list[tuple[int, str]]) -> str:
            if len(results) == 1:
                return "".join(text for _, text in items)
            return "\n".join(f"Video {index + 1}: {text}" for index, text in items)

        done = [(index, result.text) for index, result in enumerate(results) if result.ok]
        failed = [(index, result.error.message) for index, result in enumerate(results) if not result.ok]
        message = f"Finished. {len(done)} of {_count(len(results), 'video')} succeeded."
        history = max((result.history_turns or 0 for result in results), default=0)
        if history:
            message += f" Used {_count(history, 'earlier video')} as context."
        return self._view(message, output=lines(done), errors=lines(failed))

    @staticmethod
    def _view(
        message: str, *, output: str = "", errors: str = "", files: object = None, running: bool = False
    ) -> tuple:
        """Values for every output component, in the order of ``view``."""
        return (
            files,
            gr.update(interactive=not running),
            gr.update(interactive=running),
            _status(message),
            output,
            errors,
        )


def _status(message: str) -> str:
    return f'<p role="status" aria-live="polite">{message}</p>'


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _delete_when_released(folders: set[Path], tickets: Sequence[Ticket]) -> None:
    """Delete folders once no decoder has them open. Windows refuses to delete open files."""
    deadline = time.monotonic() + _RELEASE_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if all(ticket.file_released() for ticket in tickets):
            for folder in folders:
                shutil.rmtree(folder, ignore_errors=True)
            if not any(folder.exists() for folder in folders):
                return
        time.sleep(0.05)
    # Anything left is removed with the upload root when the demo stops.


def main(argv: Sequence[str] | None = None) -> None:
    defaults = DemoConfig()
    parser = argparse.ArgumentParser(description="Run the Sign2Speech upload demo in mock mode.")
    parser.add_argument("--port", type=int, help="Port to listen on (default: first free port from 7860)")
    parser.add_argument("--max-upload-mb", type=float, default=defaults.max_upload_bytes / 1e6)
    parser.add_argument("--max-duration", type=float, default=defaults.max_duration_seconds, help="Seconds per video")
    parser.add_argument("--max-frames", type=int, default=defaults.max_decoded_frames, help="Frames per video")
    parser.add_argument("--max-clips", type=int, default=defaults.max_clips, help="Videos per run")
    parser.add_argument("--queue-capacity", type=int, default=EngineConfig().queue_capacity)
    args = parser.parse_args(argv)
    config = DemoConfig(int(args.max_upload_mb * 1e6), args.max_duration, args.max_frames, args.max_clips)

    with (
        tempfile.TemporaryDirectory(prefix="s2s-demo-", ignore_cleanup_errors=True) as folder,
        InferenceEngine("mock", EngineConfig(queue_capacity=args.queue_capacity)) as engine,
    ):
        root = Path(folder).resolve()
        os.environ["GRADIO_TEMP_DIR"] = str(root)  # Keeps every upload inside the folder deleted on exit.
        demo = Demo(engine, config, root)
        try:
            demo.build().launch(server_port=args.port, **launch_options(config))
        finally:
            demo.close()


def launch_options(config: DemoConfig) -> dict:
    """Settings that keep videos and conversation text out of logs, links and browser storage."""
    return {
        "share": False,
        "run_history": False,  # Gradio would otherwise save results in the browser.
        "enable_monitoring": False,
        "max_file_size": config.max_upload_bytes,
        "ssr_mode": False,
        "footer_links": [],
    }
