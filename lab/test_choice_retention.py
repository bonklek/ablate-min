import unittest

from choice_retention import ARMS, assess, endpoints, paired
from evaluation import fingerprint


class ChoiceTests(unittest.TestCase):
    def setUp(self):
        self.panel = [dict(id=i, text=str(i), gold="A", cluster=i) for i in (7, 9)]
        self.rows = [dict(id=i, batch=n, arm=a, first="A", text="A", scores=[1, 0],
                          eos=True, family="toy", device="cpu", input=fingerprint(i), tail=[3, 4])
                     for i in (7, 9) for a in ARMS for n in (1, 2)]

    def test_endpoints_are_separate(self):
        row = self.rows[0]
        self.assertTrue(endpoints(row, "A")["strict"])
        row.update(first="The", text="The answer")
        self.assertTrue(endpoints(row, "A")["preference"])
        self.assertFalse(endpoints(row, "A")["letter"])
        row.update(first="B", text="B\n", scores=[1, 1], eos=False)
        result = endpoints(row, "B")
        self.assertTrue(result["tie"])
        self.assertFalse(result["preference"])
        self.assertTrue(result["emitted_correct"])
        self.assertFalse(result["strict"])

    def test_keep_identifiers_and_controls(self):
        self.rows[-1].update(first="B", text="B", tail=[6, 4])
        tests = assess(self.panel, self.rows, 2)["comparisons"]
        self.assertEqual(tests["candidate_2"]["strict"]["losses"], [9])
        self.assertEqual(tests["layout_candidate"]["changed_tokens"], [9])
        self.assertEqual(tests["reload_2"]["changed_tokens"], [])

    def test_reject_unpaired_evidence(self):
        for records in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                assess(self.panel, records, 2)
        for change in (dict(device="other"), dict(input=fingerprint(99)), dict(scores=[0, float("nan")])):
            with self.assertRaises(ValueError):
                assess(self.panel, [dict(self.rows[0], **change)] + self.rows[1:], 2)

    def test_cancelling_changes_are_visible(self):
        result = paired([1, 1, 2, 2], [True, True, False, False], [False, False, True, True])
        self.assertEqual(result["delta"], 0)
        self.assertEqual(result["interval"], [-1, 1])
        self.assertEqual(result["losses"], [0, 1])
        self.assertEqual(result["gains"], [2, 3])
