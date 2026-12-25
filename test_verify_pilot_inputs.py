"""CPU-only synthetic tests. No model, corpus or existing feature stores required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

from train_data import Clip, Row, TASKS
import verify_pilot_inputs as check


class PilotInputs(unittest.TestCase):
    def setUp(self):
        self.clip = Clip(Row("sentences", "val", 7, {}, "sign"),
                         torch.ones(49, 2, dtype=torch.bfloat16), (1, 14, 14), (0., .04))
        self.prompt = Mock(image=1, video=2, eos=3)
        self.prompt.tok.encode.return_value = [6]
        self.prompt.tok.decode.return_value = "sign"
        self.prompt.tok.convert_tokens_to_ids.side_effect = {"<|vision_start|>": 4, "<|vision_end|>": 5}.__getitem__
        self.prefix = [4] + [2] * 49 + [5]
        self.prompt.batch.side_effect = self.batch

    def batch(self, clips, with_target=True):
        clip, = clips
        self.assertEqual(clip.row.target, "sign" if with_target else "")
        tokens = self.prefix + ([6, 3] if with_target else [])
        data = dict(input_ids=torch.tensor([tokens]), attention_mask=torch.ones(1, len(tokens)),
                    grids=[clip.grid], features=[clip.features],
                    position_ids=torch.arange(len(tokens)).repeat(4, 1, 1))
        if with_target:
            data["labels"] = torch.tensor([[-100] * len(self.prefix) + [6, 3]])
        return data

    def test_summary(self):
        stats = check.check_clip(self.prompt, self.clip)
        self.assertEqual(stats["target_eos"], 2)
        self.assertEqual(stats["sequence"], 53)
        result = check.summarize([stats, dict(stats, index=8, sequence=54)])
        self.assertEqual(result["longest"]["index"], 8)
        self.assertEqual(result["sequence"]["p95"], 54)

    def test_reject_corrupt_span_and_mask(self):
        self.prefix[0], self.prefix[1] = 2, 4
        with self.assertRaisesRegex(ValueError, "visual placeholders"):
            check.check_clip(self.prompt, self.clip)
        self.prefix[0], self.prefix[1] = 4, 2
        supervised = self.batch([self.clip])
        supervised["labels"][0, -1] = -100
        self.prompt.batch.side_effect = lambda clips, with_target=True: (
            supervised if with_target else self.batch(clips, False))
        with self.assertRaisesRegex(ValueError, "supervision"):
            check.check_clip(self.prompt, self.clip)

    def test_reject_test_split_before_prompt(self):
        self.clip.row = Row("sentences", "test", 0, {}, "")
        with self.assertRaisesRegex(ValueError, "train or val"):
            check.check_clip(self.prompt, self.clip)
        self.prompt.batch.assert_not_called()

    def test_immutable_cache_gates(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            root = base / "frozen"
            root.mkdir()
            snapshot = dict(output=str(root), completed=2, total=3)
            for task in TASKS:
                (base / f"{task}_train.jsonl").write_bytes(b"{}\n")
                (root / f"{task}-000000.safetensors").touch()
            with patch.object(check, "FEATURES", base), patch.object(check, "SELECTION", base), \
                    patch.object(check.vc, "train_snapshot", return_value=snapshot), \
                    patch.object(check.vc, "validated_folder", return_value=base/"val") as val:
                with self.assertRaises(RuntimeError):
                    check.cache_roots("frozen")
                snapshot["completed"] = 3
                with self.assertRaises(RuntimeError):
                    check.cache_roots("wrong-signature")
                val.assert_not_called()
                self.assertEqual(check.cache_roots("frozen"), {"train": root, "val": base/"val"})
                val.assert_called_once_with(root)
                val.side_effect = RuntimeError("No committed validation")
                with self.assertRaisesRegex(RuntimeError, "No committed validation"):
                    check.cache_roots("frozen")


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
