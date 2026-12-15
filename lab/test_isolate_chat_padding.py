"""Exercise the single-case factorial using synthetic token sequences."""

import unittest

from evaluation import fingerprint
from isolate_chat_padding import batch_inputs, compare, factor, factorial


class ChatPaddingTests(unittest.TestCase):
    def test_batch_preserves_active_tokens_and_mask(self):
        ids, masks = batch_inputs([6, 0, 8], 0, 2, 3)
        self.assertEqual(ids, [[0, 0, 6, 0, 8]] * 3)
        self.assertEqual(masks, [[0, 0, 1, 1, 1]] * 3)
        ids[0][2] = 9
        self.assertEqual(ids[1][2], 6)
        for tokens, pads, size in (([], 0, 1), ([5], -1, 1), ([5], 0, 0)):
            with self.assertRaises(ValueError):
                batch_inputs(tokens, 0, pads, size)

    def test_factorial_separates_padding_and_batch_size(self):
        calls = []

        def generate(ids, masks, seed):
            calls.append((len(ids), masks[0].count(0), seed))
            return [row + ([3, 3] if masks[i][0] == 0 else [2, 1]) for i, row in enumerate(ids)]

        cells = factorial(generate, str, [6, 0, 8], 0, {1}, 2, [2, 7], [1, 3], [0, 2])
        self.assertEqual(len(cells), 8)
        self.assertEqual(calls, [(size, pad, seed) for size in (1, 3) for pad in (0, 2) for seed in (2, 7)])
        self.assertEqual({cell["input_sha256"] for cell in cells}, {fingerprint([6, 0, 8])})
        self.assertEqual(len({cell["batch_input_sha256"] for cell in cells}), 4)
        report = compare(cells, [2, 7])
        self.assertEqual(len(report["padding_differences"]), 4)
        self.assertFalse(report["batch_size_differences"])
        self.assertFalse(report["repeat_differences"])
        self.assertFalse(report["within_batch_differences"])
        self.assertEqual(cells[0]["rows"][0]["termination"], "eos")
        self.assertEqual(cells[0]["rows"][0]["end_token_id"], 1)
        self.assertEqual(cells[2]["rows"][0]["termination"], "token_limit")
        self.assertIsNone(cells[2]["rows"][0]["end_token_id"])

    def test_duplicate_rows_and_seed_changes_stay_visible(self):
        def generate(ids, masks, seed):
            return [row + [6 + index * seed] for index, row in enumerate(ids)]

        cells = factorial(generate, str, [6], 0, {1}, 1, [2, 7], [1, 2], [0, 2])
        report = compare(cells, [2, 7])
        self.assertFalse(report["padding_differences"])
        self.assertEqual(len(report["batch_size_differences"]), 4)
        self.assertEqual(len(report["repeat_differences"]), 2)
        self.assertEqual(len(report["within_batch_differences"]), 4)

    def test_reject_invalid_matrix(self):
        with self.assertRaisesRegex(ValueError, "control"):
            factor([2, 4], 1, "batch size")
        with self.assertRaisesRegex(ValueError, "control"):
            factor([0, 0], 0, "padding")
        with self.assertRaisesRegex(ValueError, "prefix"):
            factorial(lambda *_: [[7, 8]], str, [6], 0, {8}, 2, [2], [1], [0])
        with self.assertRaisesRegex(ValueError, "output batch size"):
            factorial(lambda *_: [[6, 8]], str, [6], 0, {8}, 2, [2], [2], [0])


if __name__ == "__main__":
    unittest.main()
