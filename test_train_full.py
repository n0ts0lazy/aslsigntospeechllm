"""CPU tests of full-run scheduling, validation, recovery."""

import json
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import train_full as full
from epochs import EpochStore, digest
from full_data import COUNTS, VAL, Curriculum, Plan, Validation, draw_cycle, sample
from train_data import Row


def pools():
    return {
        k: [Row("sentences", "train", i, {"dataset": k}, str(i)) for i in range(51)] for k in COUNTS
    }


class ScheduleTests(unittest.TestCase):
    def test_cycle_continues_through_boundary_and_restart(self):
        items = list(range(43))
        whole = draw_cycle(items, 0, 120, 42, "a")
        self.assertEqual(whole[27:81], draw_cycle(items, 27, 54, 42, "a"))
        self.assertEqual(sorted(whole[:43]), items)
        self.assertEqual(sorted(whole[43:86]), items)
        self.assertNotEqual(whole[:43], whole[43:86])

    def test_quota_and_seed(self):
        plan = Plan(draws=100)
        items = pools()
        for epoch in range(1, plan.epochs + 1):
            stage, rows, exposure = sample(items, plan, epoch)
            label, quotas = plan.phase(epoch)
            self.assertEqual(label, stage)
            self.assertEqual(Counter(r.source for r in rows), quotas)
            self.assertEqual(sum(x["draws"] for x in exposure.values()), plan.draws)
            self.assertEqual(rows, sample(items, plan, epoch)[1])
        self.assertEqual(plan.phase(1)[1]["how2sign"], 30)
        self.assertEqual(plan.phase(plan.epochs)[1]["openasl"], 55)
        with self.assertRaises(ValueError):
            plan.phase(plan.epochs + 1)
        with self.assertRaises(ValueError):
            Validation(None, [Row("sentences", "test", 0, {}, "")], 4, None)

    def test_reject_missing_validation(self):
        plan = Plan()
        with self.assertRaises(ValueError):
            full.check_scores(dict(train_clips=plan.draws, domains={}), plan)

    def test_foundation_boundary_and_phase_local_improvement(self):
        plan = Plan(draws=100, patience=3)
        cur = Curriculum(plan)
        for n, score in enumerate([16.58, 15.37, 17.11, 15.95, 17.06, 17.06], 1):
            stats = cur.record(n, "Foundation", score)
        self.assertEqual(stats, dict(phase_best=17.11, stale=3))
        self.assertEqual((cur.done, cur.best, cur.stale), (6, None, 0))
        self.assertEqual(cur.timeline[6], "Translation")
        self.assertEqual(cur.record(7, "Translation", 15), dict(phase_best=15, stale=0))
        self.assertEqual(cur.record(8, "Translation", 15)["stale"], 1)
        self.assertEqual(cur.record(9, "Translation", 16), dict(phase_best=16, stale=0))
        for n in range(10, 13):
            cur.record(n, "Translation", 15)
        self.assertEqual(cur.timeline, ["Foundation"] * 6 + ["Translation"] * 6 + ["Refinement"] * 4)
        self.assertEqual((cur.best, cur.stale), (None, 0))
        items = pools()
        stage, rows, _ = sample(items, plan, 13, slots=cur.slots)
        self.assertEqual(stage, "Refinement")
        for source, amount in plan.phase(15)[1].items():
            start = 6 * (plan.phase(1)[1][source] + plan.phase(7)[1][source])
            expected = draw_cycle(items[source], start, amount, plan.seed, source)
            self.assertEqual([r for r in rows if r.source == source], expected)

    def test_exact_parent_and_fallback(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            original = EpochStore(folder, "old")
            try:
                with original.epoch() as (_, _, save):
                    save(lambda f: f.write(b"original"), dict(chrf=10., val_loss=3.))
                _, path, _ = original.latest()
            finally:
                original.db.close()
            parent = dict(epoch=1, signature="old", sha256=digest(path))
            store = EpochStore(folder, "new", parent=parent)
            try:
                self.assertEqual(store.latest()[1], path)
                with store.epoch() as (_, _, save):
                    save(lambda f: f.write(b"continuation"), dict(chrf=12., val_loss=2.))
                latest = store.latest()[1]
                store.signature = "changed"
                with self.assertRaisesRegex(ValueError, "signature"):
                    store.latest()
                store.signature = "new"
                latest.write_bytes(b"corrupted")
                self.assertEqual(store.latest()[1], path)
                parent["sha256"] = "wrong"
                with self.assertRaisesRegex(ValueError, "Continuation checkpoint"):
                    store.latest()
            finally:
                store.db.close()

    def test_translation_waits_for_five_misses(self):
        cur = Curriculum(Plan())
        for n, value in enumerate([16, 15, 17, 16, 16, 16], 1):
            cur.record(n, "Foundation", value)
        cur.record(7, "Translation", 16.98)
        for n in range(8, 12):
            cur.record(n, "Translation", 16)
        self.assertEqual((cur.stale, cur.timeline[cur.done]), (4, "Translation"))
        self.assertEqual(cur.record(12, "Translation", 16)["stale"], 5)
        self.assertEqual((cur.stale, cur.timeline[cur.done]), (0, "Refinement"))

    def test_resume_validation_failure_and_advance_after_three_per_phase(self):
        """Run the real loop and checkpoint store with a deterministic CPU worker."""
        history = []
        failures = {2, 5, 7}

        class Worker:
            def __init__(self, *args, **kwargs):
                self.step = self.stale = 0
                self.best = float("-inf")
                self.model = None
                self.scheduler = SimpleNamespace(last_epoch=0)
                self.telemetry = Mock()
                self.total = kwargs["total_steps"]
                self.cfg = args[0]
                self.scheduler.get_last_lr = lambda: [
                    self.cfg.lr * full.learning_rate_factor(self.step, self.total, self.cfg.warmup)
                ]
                self.optim = SimpleNamespace(param_groups=[])

            def save(self, handle):
                handle.write(json.dumps([self.step, self.best, self.stale]).encode())

            def restore(self, path):
                if path:
                    self.step, self.best, self.stale = json.loads(path.read_bytes())
                    self.scheduler.last_epoch = self.step

            def train(self, n):
                history.append((n, self.step, self.train_rows))
                self.step += 7
                self.scheduler.last_epoch = self.step

            def validate(self, n):
                if n in failures:
                    failures.remove(n)
                    raise RuntimeError("power loss during validation")
                self.stale = n - 1
                self.best = 20.0
                return dict(
                    chrf=21.0 - n,
                    bleu=1.0,
                    val_loss=2.0,
                    train_loss=1.9,
                    best=self.best,
                    stale=self.stale,
                    train_clips=100,
                    domains={k: dict(count=v) for k, v in VAL.items()},
                )

        plan = Plan(draws=100, patience=3)
        with (
            TemporaryDirectory() as folder,
            patch.object(full, "Pilot", Worker),
            patch.object(full, "population", return_value=(pools(), [])),
            patch.object(full, "Validation"),
            patch.object(full.vc, "validated_folder"),
            patch("benchmark_qwen.trainable_hash", return_value="seed"),
        ):
            store = EpochStore(Path(folder), "cpu")
            self.addCleanup(store.db.close)
            args = (store, plan, full.settings(plan), None, None, {"initial": "seed"}, None, False)
            with self.assertRaisesRegex(RuntimeError, "power loss"):
                full.train_epochs(*args)
            self.assertEqual(store.latest()[0], 1)
            for last in (4, 6):
                with self.assertRaisesRegex(RuntimeError, "power loss"):
                    full.train_epochs(*args)
                self.assertEqual(store.latest()[0], last)
            full.train_epochs(*args)
            self.assertEqual(store.latest()[0], 12)
            self.assertEqual([x[0] for x in history], [1, 2, 2, 3, 4, 5, 5, 6, 7, 7, 8, 9, 10, 11, 12])
            for i in (1, 5, 8):
                self.assertEqual(history[i], history[i+1])
            metrics = [json.loads(m) for m, in store.db.execute("SELECT metrics FROM epochs ORDER BY epoch")]
            self.assertEqual([r["stale"] for r in metrics], [0, 1, 2, 3]*3)
            self.assertEqual([r["best"] for r in metrics], [20.]*12)
            self.assertEqual([r["phase_best"] for r in metrics], [20.]*4 + [16.]*4 + [12.]*4)
            self.assertEqual(len(list(Path(folder).glob("*.bundle"))), 3)
            full.train_epochs(*args)
            self.assertEqual(len(history), 15)
            store.db.close()


if __name__ == "__main__":
    unittest.main()
