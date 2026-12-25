"""Check the alignment objective, dropout parity and exclusions without running a trainer."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import torch
from torch.nn import functional as F

from train_data import Row, Clip
from video_alignment import POLICY, Partners, Alignment, paired_backward


def row(i, target, domain="openasl", source="segment"):
    return Row("sentences", "train", i, dict(source=source, dataset=domain, id=str(i),
               sha256=f"sha-{i}", frames=122), target)


class AlignmentTests(TestCase):
    def test_cycle_boundary_pairs_one_occurrence_per_domain(self):
        from grounding import GroundedAlignment
        from train_pilot import microbatches

        a, b = row(0, "He will be there"), row(1, "What are the signs")
        c, d = row(2, a.target, "how2sign"), row(3, b.target, "how2sign")
        partners = Partners(dict(openasl=[a, b], how2sign=[c, d]), POLICY)
        first = Clip(a, torch.zeros(784, 8), (16, 14, 14), tuple(range(32)))
        other = replace(first, row=c)
        repeat = replace(first)
        word = replace(first, row=replace(a, task="words"))
        with TemporaryDirectory() as tmp, patch("video_alignment.read_clip",
                side_effect=lambda _, r: replace(first, row=r)) as read:
            job = GroundedAlignment(partners, Path(tmp), Path(tmp), 13, 3)
            for i, (left, right) in enumerate(((first, repeat), (repeat, first))):
                window = [word, left, other, right]
                job.prepare(window)
                groups = list(microbatches(window, 4, lambda: 16.0))
                self.assertEqual([id(g[0]) for g in groups], list(map(id, window)))
                flags = [job.negative(g) is not None for g in groups]
                self.assertEqual(flags, [False, True, True, False])
                self.assertEqual(read.call_count, 2 * (i + 1))
                self.assertEqual(job.selected, {a.index: b, c.index: d})
                self.assertIs(job.anchors[a.index], left)
                with self.assertRaisesRegex(RuntimeError, "selected 2, processed 0"):
                    job.record(12044 + i, 16, 1.0)

    def test_match_rejections_and_coverage(self):
        a = row(0, "We should visit our friends")
        b = row(1, "Books are for reading")
        out = row(2, b.target, source="other")
        duplicate = replace(b, record={**b.record, "sha256": a.record["sha256"]})
        same = row(3, a.target.lower() + "!")
        long = replace(b, record={**b.record, "frames": 400})
        too_short = replace(b, record={**b.record, "frames": 30})
        for invalid in (out, duplicate, same, long, too_short):
            index = Partners({"openasl": [a, invalid], "how2sign": []}, POLICY)
            self.assertIsNone(index.match(a))
        c, d = row(4, a.target, "how2sign"), row(5, b.target, "how2sign")
        pools = dict(openasl=[a, b], how2sign=[c, d])
        index = Partners(pools, POLICY)
        self.assertEqual(index.choose([a, c, b, d]), {0: b, 4: d})
        self.assertEqual(index.choose([replace(a, task="words")]), {})
        for split in ("val", "test"):
            with self.assertRaises(ValueError):
                index.choose([replace(a, split=split)])
            with self.assertRaises(ValueError):
                Partners(dict(pools, openasl=[replace(a, split=split)]), POLICY)

    def test_sequential_gradient_matches_joint_with_dropout(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.head = torch.nn.Linear(9, 7)
                self.dropout = torch.nn.Dropout(.15)

            def forward(self, features, labels):
                return F.cross_entropy(self.head(self.dropout(features[0])), labels)

        torch.manual_seed(73)
        model = Model()
        labels = torch.arange(7)
        x, y = torch.randn(2, 7, 9)
        before = torch.get_rng_state()
        a = model([x], labels)
        torch.set_rng_state(before)
        b = model([y], labels)
        expected_rng = torch.get_rng_state()
        t, w = POLICY["temperature"], POLICY["weight"]
        penalty = w * t * F.softplus((a - b) / t)
        ((a + penalty) * len(labels)).backward()
        expected = [p.grad.clone() for p in model.parameters()]
        model.zero_grad(set_to_none=True)
        torch.set_rng_state(before)
        ce, stats = paired_backward(model, dict(features=[x], labels=labels), y, len(labels), POLICY)
        torch.testing.assert_close(ce, a.detach())
        self.assertAlmostEqual(stats[2], penalty.item())
        self.assertEqual(stats[-1], 0)
        self.assertTrue(torch.equal(expected_rng, torch.get_rng_state()))
        for grad, p in zip(expected, model.parameters(), strict=True):
            torch.testing.assert_close(grad, p.grad)
        with self.assertRaises(ValueError):
            paired_backward(model.eval(), dict(features=[x], labels=labels), y, len(labels), POLICY)

    def test_preloader_replaces_only_the_video(self):
        a, b = row(0, "He will be there"), row(1, "What are the signs")
        index = Partners(dict(openasl=[a, b], how2sign=[]), POLICY)
        anchor = Clip(a, torch.randn(784, 8), (16, 14, 14), tuple(range(32)))
        donor = replace(anchor, row=b, features=torch.randn_like(anchor.features))
        with TemporaryDirectory() as tmp, patch("video_alignment.read_clip", return_value=donor):
            job = Alignment(index, Path(tmp), Path(tmp), 9, 1)
            job.prepare([anchor])
            self.assertIs(job.negative([anchor]), donor.features)
            with self.assertRaises(ValueError):
                job.negative([anchor, donor])
            donor.grid = (15, 14, 14)
            with self.assertRaises(ValueError):
                job.negative([anchor])
