"""CPU-only tests of the foreground entry points."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from filelock import FileLock

import train_launch as launch
from train_pilot import memory_exit


class LaunchTests(unittest.TestCase):
    def test_training_lock_and_signature(self):
        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            folder = root / "cache"
            folder.mkdir()
            (folder / "progress.json").write_text(json.dumps(dict(total=2, completed=2, output="abc")))
            with FileLock(root / "cache.lock"):
                with self.assertRaises(RuntimeError):
                    launch.completed_cache(Path("abc"), root)
                launch.completed_cache(Path("abc"), root, locked=True)
                with self.assertRaises(RuntimeError):
                    launch.completed_cache(Path("other"), root, locked=True)

    @patch("subprocess.call", return_value=0)
    def test_memory_error_retries_once(self, call):
        def fail():
            with memory_exit(Mock()):
                raise MemoryError("synthetic")
        with patch.dict(os.environ, S2S_RECOVER_LOW_MEMORY="0"):
            with self.assertRaises(SystemExit) as result:
                launch.run_with_recovery(fail)
            self.assertEqual(result.exception.code, 0)
            self.assertEqual(call.call_args.kwargs["env"]["S2S_RECOVER_LOW_MEMORY"], "1")
        with patch.dict(os.environ, S2S_RECOVER_LOW_MEMORY="1"):
            with self.assertRaises(SystemExit) as result:
                launch.run_with_recovery(fail)
            self.assertEqual(result.exception.code, launch.MEMORY_EXIT)
        call.assert_called_once()

    @patch("subprocess.call")
    def test_other_errors_propagate(self, call):
        with self.assertRaises(ValueError):
            launch.run_with_recovery(Mock(side_effect=ValueError()))
        self.assertEqual(launch.run_with_recovery(lambda: 42), 42)
        call.assert_not_called()

    def test_qlora_import(self):
        import qlora_start
        self.assertTrue(callable(qlora_start.run_stage))
