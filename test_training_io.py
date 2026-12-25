"""CPU regression checks for the shared reader queue and pinned upload worker."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock, patch

from pilot_preload import lookahead
from train_dashboard import Telemetry
from train_data import io_pool, prefetch
from train_pilot import memory_exit, timed_windows, validation_targets


class TrainingIO(unittest.TestCase):
    def test_validation_only_shares_frozen_features(self):
        inputs = dict(grids=[(3, 14, 14)], features=[object()], input_ids=object())
        batch = dict(grids=inputs["grids"], features=[object()], input_ids=object(),
                     labels=object(), attention_mask=object(), position_ids=object())
        with patch("train_pilot.transfer", side_effect=lambda values: dict(values)) as upload:
            result = validation_targets(batch, inputs)
            self.assertNotIn("features", upload.call_args.args[0])
            self.assertIs(result["features"], inputs["features"])
            self.assertIsNot(batch["features"], inputs["features"])
            self.assertNotIn("labels", inputs)
            for key in ("input_ids", "attention_mask", "position_ids", "labels"):
                self.assertIs(result[key], batch[key])
            with self.assertRaises(ValueError):
                validation_targets(dict(batch, grids=[(4, 14, 14)]), inputs)
            upload.assert_called_once()

    def test_wait_excludes_processing_and_preserves_partial_window(self):
        with patch("train_pilot.time.perf_counter", side_effect=[1, 1.5, 81, 81.25, 100]):
            rows = list(timed_windows(range(3), 2))
        self.assertEqual(rows, [((0, 1), .5), ((2,), .25)])
        with TemporaryDirectory() as tmp:
            telemetry = Telemetry(tmp)
            for step, (window, wait) in enumerate(rows, 1):
                telemetry.loader_wait(11, 3, step, len(window), wait, 8.1)
            with (Path(tmp) / "loader.csv").open(newline="") as stream:
                logged = list(csv.DictReader(stream))
            self.assertEqual([float(x["window_wait_ms"]) for x in logged], [500, 250])
            self.assertEqual(float(logged[-1]["update_ms"]), 8100)
            self.assertEqual(logged[-1]["clips"], "1")
            self.assertFalse((Path(tmp) / "progress.json").exists())

    def test_ordered_lookahead_refills_before_window_boundary(self):
        submitted = []

        def source():
            for n in range(144):
                submitted.append(n)
                yield n

        with memory_exit(Mock()):
            depth = 999
            stream = prefetch(source(), lambda i: i, 4, lambda: depth)
            for i in range(16):
                self.assertEqual(next(stream), i)
            self.assertEqual(len(submitted) - 16, 64)
            depth = 2
            for i in range(16, 78):
                self.assertEqual(next(stream), i)
            self.assertEqual(len(submitted), 80)
            self.assertEqual(list(stream), list(range(78, 144)))

    def test_pool_lifetime_across_epochs_and_steps(self):
        readers, uploads = set(), set()
        with memory_exit(Mock()):
            with io_pool("ASL-read", 4) as reader, io_pool("ASL-upload", 1) as upload:
                self.assertIsNot(reader, upload)
            for _ in range(3):
                with io_pool("ASL-read", 4) as pool:
                    self.assertIs(pool, reader)
                for _ in range(2):  # Training and validation reuse the readers.
                    readers.update(prefetch(range(40), lambda _: threading.current_thread(), 4, lambda: 64))
                for _ in range(32):
                    uploads.update(lookahead(range(3), lambda _: threading.current_thread()))
            self.assertTrue(1 <= len(readers) <= 4)
            self.assertEqual(len(uploads), 1)
            self.assertTrue(all(t.is_alive() for t in readers | uploads))
        self.assertFalse(any(t.is_alive() for t in readers | uploads))

    def test_failure_and_early_close_do_not_cross_windows(self):
        def fail(i):
            if i == 1:
                raise ValueError("read failure")
            return i

        with memory_exit(Mock()):
            with self.assertRaisesRegex(ValueError, "read failure"):
                list(prefetch(range(100), fail, 4, lambda: 64))
            with self.assertRaisesRegex(ValueError, "read failure"):
                list(lookahead(range(3), fail))
            started, finished = threading.Event(), threading.Event()

            def prepare(i):
                if i == 1:
                    started.set()
                    finished.set()
                return i

            stream = lookahead(range(4), prepare)
            self.assertEqual(next(stream), 0)
            self.assertTrue(started.wait(5))
            stream.close()
            self.assertTrue(finished.is_set())
            self.assertEqual(list(lookahead([42], prepare)), [42])


if __name__ == "__main__":
    unittest.main()
