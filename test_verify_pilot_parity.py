"""Synthetic checks of sample selection, timestamps, comparison and exclusivity."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from filelock import FileLock
import torch

from train_data import Clip, PILOT, Row
import verify_pilot_logits as gpu
from verify_pilot_parity import fixtures, presentation_clock


class PilotParity(unittest.TestCase):
    def test_fixed_training_draw(self):
        rows = [Row("sentences", "train", i, {"dataset": source}, "")
                for i, source in enumerate(source for source, n in PILOT.items() for _ in range(n))]
        selected = fixtures(rows)
        self.assertEqual(len(selected), 32)
        self.assertEqual((selected[0].index, selected[7].index), (0, 1023))
        with self.assertRaises(ValueError):
            fixtures(rows + [Row("words", "test", 0, {}, "")])
        rows[-1] = rows[-2]
        with self.assertRaises(ValueError):
            fixtures(rows)

    def test_timeline_preserves_variable_rate_and_halfway_rounding(self):
        times = [0., 1/30, 0.05, 0.0667, 1.2, 1.3, 42+7/12, 42+7/12]
        ticks, rate = presentation_clock(times)
        self.assertEqual([t/rate for t in ticks], times)
        with self.assertRaises(ValueError):
            presentation_clock([0., .2, .1])

    def test_differences_report(self):
        x = torch.tensor([[2., 1.], [0., 1.]])
        self.assertTrue(gpu.differences(x, x)["exact"])
        y = x.clone()
        y[1, 0] = 2
        self.assertEqual(gpu.differences(x, y, top1=True),
                         dict(exact=False, max_abs=2., rms=1., changed_top1=1))
        y[0, 0] = float("inf")
        with self.assertRaises(FloatingPointError):
            gpu.differences(x, y)
        with self.assertRaises(ValueError):
            gpu.differences(x, y[:1])

    def test_idle_gpu_required(self):
        with TemporaryDirectory() as tmp, patch.object(gpu, "RUN", Path(tmp)), patch.object(gpu, "run") as run:
            for job in ("cache", "train"):
                with FileLock(Path(tmp) / (job + ".lock"), timeout=0):
                    with self.assertRaisesRegex(SystemExit, "active"):
                        gpu.main()
            run.assert_not_called()
            gpu.main()
            run.assert_called_once_with()

    def test_direct_and_cached_paths_compare_separate_inputs(self):
        row = Row("words", "train", 10, {"dataset": "ms-asl"}, "word")
        cache = Clip(row, torch.tensor([[1., 2.]]), (1, 2, 2), (0., .1))
        direct = torch.tensor([[3., 2.]])
        model = Mock(text_rows=2)
        # A third reserved row must never enter the top prediction comparison.
        def project(*, features, bypass):
            self.assertTrue(bypass)
            return torch.cat([features, torch.tensor([[10.]])], dim=1), torch.tensor([1])

        model.target_logits.side_effect = project
        prompt = Mock()
        prompt.batch.side_effect = lambda clips: dict(features=clips[0].features)
        with patch.object(gpu, "read_clip", return_value=cache), patch.object(gpu, "load_model") as load, \
             patch.object(gpu, "transfer", side_effect=lambda data: data), \
             patch.object(torch, "autocast", return_value=nullcontext()), patch("builtins.print"):
            load.return_value.eval.return_value = model
            result, = gpu.compare_logits([row], None, prompt, None, [direct], Mock())
        self.assertEqual(result["logits"]["changed_top1"], 1)
        self.assertFalse(result["vision"]["exact"])
        self.assertEqual(model.target_logits.call_count, 2)
        self.assertEqual(cache.features.tolist(), [[1., 2.]])
