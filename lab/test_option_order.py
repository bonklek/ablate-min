import unittest

from evaluation import fingerprint
from option_order import SIDES, assess, reverse


class ReversalTests(unittest.TestCase):
    def setUp(self):
        self.panel = [dict(id=i, cluster=i, text=f"Pick {i}\nA. {i}\nB. other\nLetter only",
                           gold="A") for i in (8, 9)]
        self.rows = [[dict(id=i, batch=2, arm=a, family="toy", device="cpu",
                           input=fingerprint([i, o]), first="A") for a in SIDES for i in (8, 9)]
                     for o in (0, 1)]

    def test_repeat_and_nonletter_do_not_earn_credit(self):
        self.rows[1][2]["first"] = "B"
        self.rows[1][3]["first"] = ""
        result = assess(self.panel, reverse(self.panel), *self.rows, 2)
        self.assertEqual(result["arms"]["stock"]["repeated_letter"], 2)
        self.assertEqual(result["arms"]["candidate"]["either_nonletter"], 1)
        self.assertEqual(result["both_correct"]["gains"], [8])
        self.assertEqual(result["both_correct"]["after"], 1)

    def test_reject_invalid_replays(self):
        swapped = reverse(self.panel)
        self.assertEqual(reverse(swapped), self.panel)
        for invalid in (self.panel, swapped[::-1], [dict(swapped[0], gold="A"), swapped[1]]):
            with self.assertRaises(ValueError):
                assess(self.panel, invalid, *self.rows, 2)
        for bad in (self.rows[0], self.rows[1][:-1], self.rows[1][::-1]):
            with self.assertRaises(ValueError):
                assess(self.panel, swapped, self.rows[0], bad, 2)
