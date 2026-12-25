import unittest

import numpy as np

from frame_panel import ARMS, BANDS, DOMAINS, sample_indices, selection
from frame_report import paired
class Frames(unittest.TestCase):
    def test_timestamps(self):
        times = np.arange(113, dtype=float) / 25
        for n in ARMS:
            ids = sample_indices(times, n)
            self.assertEqual((ids[0], ids[-1], len(set(ids))), (0, 112, n))
        with self.assertRaises(ValueError):
            sample_indices(times[:56], 64)

    def test_panel_and_semantic_delta(self):
        rows = [dict(source=str((d, lo, i)), sha256=str((lo, i, d)), dataset=d, frames=lo)
                for d in DOMAINS for lo, _ in BANDS for i in range(4)]
        items = selection(rows, 2)
        self.assertEqual(len(items), 12)
        self.assertEqual(sum(it["first"] == 64 for it in items), 6)
        refs = {it["index"]: "This is a sentence." for it in items}
        docs = {i: dict(text=r, tokens=5, encode_s=1, generate_s=1, targets=6,
                        generation_peak_gib=8, loss=2) for i, r in refs.items()}
        result, ci = paired(items, refs, {"32": docs, "64": docs},
                            {"32": dict.fromkeys(refs, .2), "64": dict.fromkeys(refs, .3)})
        self.assertEqual(result["all"]["32"]["chrf"], 100.)
        np.testing.assert_allclose(ci, [.1, .1])
        rows[0]["split"] = "test"
        with self.assertRaises(ValueError):
            selection(rows, 2)


if __name__ == "__main__":
    unittest.main()
