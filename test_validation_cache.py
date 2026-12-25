"""Exercise validation routing with synthetic manifests only."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch
import torch
from safetensors.torch import save_file

import feature_cache as worker
import validation_cache as vc
import storage_paths
from train_data import Row, read_clip, read_validation_clip, iter_evaluation_features
from train_pilot import validation_features


class RoutingTests(unittest.TestCase):
    def test_dispatch(self):
        with patch.object(worker, "main") as run, patch.object(worker.vf, "main") as probe:
            worker.cli(["--validation"])
            run.assert_called_once_with(validation=True)
            run.reset_mock()
            worker.cli(["--test"])
            run.assert_called_once_with(test=True)
            worker.cli(["--probe"])
            probe.assert_called_once_with(True)
            for args in (["--val"], ["--validation", "--probe"], ["--validation", "--test"]):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    worker.cli(args)
            run.assert_called_once_with(test=True)

    def test_isolated_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for task in vc.TASKS:
                (root / (task + "_val.jsonl")).write_text(json.dumps({"split": "val"}))
            with patch.object(vc, "VALIDATION_FEATURES", root / "heldout"):
                spec = vc.validation_spec(root / "train", root)
            output = vc.output(spec)
            self.assertEqual(output.parent, root / "heldout")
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

    def test_heldout_paths_and_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = {"dataset":"how2sign", "id":"unique", "sha256":"ok",
                    "text":"reference", "label":"do not pass", "path":"input.mp4"}
            for task in vc.TASKS:
                for split in ("val","test"):
                    (root / f"{task}_{split}.jsonl").write_text(json.dumps(data))
            with patch.object(vc,"VALIDATION_FEATURES",root/"val"), patch.object(vc,"TEST_FEATURES",root/"test"):
                val = vc.validation_spec(root/"train", root)
                test = vc.validation_spec(root/"train", root, test=True)
            self.assertNotEqual(val["signature"], test["signature"])
            self.assertNotEqual(vc.output(val), vc.output(test))
            self.assertNotEqual(vc.log_folder(val,root), vc.log_folder(test,root))
            raw = list(vc.batches(32, root, test=True))
            self.assertNotIn("text",raw[0][2][0][1])
            self.assertNotIn("label",raw[0][2][0][1])
            self.assertNotIn("word_id",raw[0][2][0][1])
            row = Row("sentences","val",0,data,"reference")
            for spec in (val, test):
                path = vc.output(spec) / "sentences"
                path.mkdir(parents=True)
                meta = [["sentences","how2sign","unique","ok",[1,14,14],[0,1],[0.,.04]]]
                save_file({"0": torch.ones((49,4096), dtype=torch.bfloat16)}, path / row.shard,
                          metadata={"revision": worker.vf.REV,"rows":json.dumps(meta)})
            with patch.object(vc,"read_plan",return_value={"spec":val}), \
                 patch.object(vc,"validated_folder",return_value=vc.output(val)), \
                 patch.object(worker.vf,"load_vision",side_effect=AssertionError("unexpected vision load")):
                clips = validation_features([row], Mock(), root/"train")
                self.assertEqual(len(clips), 1)
                self.assertEqual(clips[0].row.target,"reference")
            with patch.object(vc, "validated_folder",return_value=vc.output(test)), \
                 patch.object(vc, "batches",return_value=raw):
                features = list(iter_evaluation_features(root/"train","test","sentences"))
            self.assertEqual(features[0].row.target,"")
            self.assertEqual(features[0].row.split,"test")
            with self.assertRaises(ValueError):
                read_validation_clip(vc.output(val), features[0].row)
            with self.assertRaises(ValueError):
                read_clip(root,features[0].row)

    def test_guard_targets_destination(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(storage_paths,"_write_root",None):
            root=Path(tmp)
            storage_paths.set_cache_destination(root/"future"/"features")
            with patch.object(storage_paths.shutil,"disk_usage") as du:
                storage_paths.cache_free()
                du.assert_called_once_with(root)
