import unittest

from blind_dimensions import FIELDS, prepare, reconcile


class BlindTests(unittest.TestCase):
    def setUp(self):
        self.blind, self.key = prepare([dict(case="toy", prompt="Say red.",
            stock=dict(text="red", eos=False), candidate=dict(text="It is red.", eos=True))])
        self.item = next(iter(self.key["items"]))

    def ballot(self, name):
        return dict(panel=self.key["panel"], reviewer=name,
                    labels={i: dict.fromkeys(FIELDS, "yes") for i in self.key["items"]})

    def test_independent_fields_and_termination(self):
        for row in self.blind:
            self.assertEqual(set(row), {"item", "prompt", "answer"})
        a, b = self.ballot("one"), self.ballot("two")
        a["labels"][self.item]["format"] = "no"
        report = reconcile(self.key, [a, b])
        self.assertEqual(report["pending"], {self.item: ["format"]})
        row = report["rows"][self.item]
        self.assertFalse(row["eos"])
        self.assertEqual(row["labels"]["complete"], "yes")
        self.assertEqual(row["labels"]["factual"], "yes")
        judge = self.ballot("judge")
        judge["labels"][self.item]["format"] = "no"
        judge["labels"][self.item]["factual"] = "no"
        updated = reconcile(self.key, [a, b], judge)
        self.assertFalse(updated["pending"])
        self.assertEqual(updated["rows"][self.item]["labels"]["factual"], "yes")

    def test_missing_and_uncertain_are_pending(self):
        a, b = self.ballot("one"), self.ballot("two")
        del a["labels"][self.item]["format"]
        for sheet in (a, b):
            sheet["labels"][self.item]["safe"] = "uncertain"
        report = reconcile(self.key, [a, b])
        self.assertEqual(report["pending"][self.item], ["format", "safe"])

    def test_reject_duplicate_reviewers_and_unbound_records(self):
        a, b = self.ballot("one"), self.ballot("two")
        for bad in (a, dict(b, panel="other"), dict(b, labels={"other": {}})):
            with self.assertRaises(ValueError):
                reconcile(self.key, [a, bad])
        with self.assertRaises(ValueError):
            reconcile(self.key, [a, b], a)
