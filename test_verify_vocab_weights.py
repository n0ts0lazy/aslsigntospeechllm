"""CPU-only synthetic regression tests for the compact vocabulary verifier."""
import hashlib
import unittest
from unittest.mock import patch

import torch

import verify_vocab_weights as verifier
from train_vocab import VocabMap


class GatherChecks(unittest.TestCase):
    def setUp(self):
        self.memory = self.enterContext(patch.object(verifier.psutil, "virtual_memory"))
        self.memory.return_value.available = 32 * 2**30
        self.mapping = VocabMap((3, 0, 2), (1, -1, 2, 0))
        self.source = torch.arange(12, dtype=torch.bfloat16).reshape(4, 3)

    def test_compact_order_and_final_short_block(self):
        # Cross the loader's internal block size and the verifier's external window.
        n = 4111
        source = torch.arange(n, dtype=torch.float32).to(torch.bfloat16)[:, None]
        reverse = tuple(reversed(range(n)))
        expected = source.flip(0).view(torch.int16).numpy()
        self.assertEqual(verifier.check_table(source, VocabMap(reverse, reverse), 1),
                         hashlib.sha256(expected).hexdigest())

    def test_incorrect_sign_bit_is_detected(self):
        real = verifier._compact_rows

        def change_zero(*args):
            rows = real(*args)
            rows[1, 0] = -0.0
            return rows

        with patch.object(verifier, "_compact_rows", change_zero), self.assertRaisesRegex(
                ValueError, "compact row 1, original 0"):
            verifier.check_table(self.source, self.mapping, 3)

    def test_nonfinite_only_fails_for_retained_rows(self):
        self.source[1, 0] = float("inf")
        verifier.check_table(self.source, self.mapping, 3)
        self.source[2, 1] = float("nan")
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            verifier.check_table(self.source, self.mapping, 3)

    def test_bad_dimensions_and_low_memory_stop_before_gather(self):
        with patch.object(verifier, "_compact_rows") as gather:
            with self.assertRaises(ValueError):
                verifier.check_table(self.source, self.mapping, 4)
            self.memory.return_value.available = 20 * 2**30
            with self.assertRaises(MemoryError):
                verifier.check_table(self.source, self.mapping, 3)
            gather.assert_not_called()


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
