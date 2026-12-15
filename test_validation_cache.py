"""Exercise validation routing with synthetic manifests only."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import feature_cache as worker
import validation_cache as vc


class RoutingTests(unittest.TestCase):
    def test_dispatch(self):
        with patch.object(worker, "main") as run, patch.object(worker.vf, "main") as probe:
            worker.cli(["--validation"])
            run.assert_called_once_with(validation=True)
            worker.cli(["--probe"])
            probe.assert_called_once_with(True)
            for args in (["--val"], ["--validation", "--probe"]):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    worker.cli(args)
            run.assert_called_once_with(validation=True)

    def test_isolated_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task in vc.TASKS:
                (root / (task + "_val.jsonl")).write_text(json.dumps({"split": "val"}))
            spec = vc.validation_spec(root / "train", root)
            output = vc.output(spec)
            batches = vc.batches(32, root)
            with patch.object(vc, "batches", return_value=batches), patch.object(worker, "schedule") as train:
                jobs = list(worker.pending(output, validation=True))
                train.assert_not_called()
            self.assertEqual([j[0] for j in jobs],
                             [output / t / (t + "-000000.safetensors") for t in vc.TASKS])
            self.assertFalse((root / "train").exists())
            with self.assertRaises(RuntimeError):
                vc.verify_training(dict(total=2, completed=1, output=spec["training"]), spec)
            with self.assertRaises(RuntimeError):
                vc.finish(spec, {})
