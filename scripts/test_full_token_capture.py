"""CPU checks for the full-token training path."""
import unittest
from unittest.mock import patch

import numpy as np

import train_cognitive_pillar as trainer


class FullCaptureTests(unittest.TestCase):
    def test_all_positions_including_short_tail(self):
        positions = [0, 3, 6, 9, 12, 15, 18, 5]
        ids = list(range(13217))
        seen = []
        with patch.object(trainer, "mx", create=True) as mx:
            mx.float16 = np.float16
            for part in trainer.token_windows(trainer.fit_tokens(ids, 0)):
                buffers = {}
                # Two small components preserve exact integer IDs in float16.
                x = np.array([divmod(i, 100) for i in part])[None]
                for pos in positions:
                    trainer._build_capture_wrapper(lambda a: a, pos, buffers, 0)(x)
                for a in trainer.unpack_window(buffers, positions, len(part)):
                    np.testing.assert_array_equal(a, x[0])
                seen.extend(part)
        self.assertEqual(seen, ids)

    def test_every_prompt_once(self):
        for n, steps in [(1163, 120), (2048, 40), (1122, 40)]:
            seen = [i for s in range(1, steps + 1) for i in trainer.step_indices(n, steps, s)]
            self.assertEqual(seen, list(range(n)))

    def test_capped_prompt_keeps_both_ends_in_one_window(self):
        ids = trainer.fit_tokens(list(range(7373)), 1024)
        self.assertEqual(ids, list(range(512)) + list(range(7373 - 512, 7373)))
        self.assertEqual(len(list(trainer.token_windows(ids, 1024))), 1)

    def test_last_capture_layer(self):
        escaped = {0, 1, 2, 3, 6, 7, 11, 14, 15, 18, 19, 23, 24, 26, 27, 31, 35, 38, 39}
        comp = [i for i in range(40) if i not in escaped]
        self.assertEqual(trainer.last_capture_layer(comp, [0, 3, 6, 9, 12, 15, 18, 5]), 34)

    def test_missing_tokens_raise(self):
        with self.assertRaises(RuntimeError):
            trainer.unpack_window({0: [np.zeros((8, 2))]}, [0], 512)


if __name__ == "__main__":
    unittest.main()
