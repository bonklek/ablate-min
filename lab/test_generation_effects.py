import unittest
from itertools import product

from generation_effects import LAYOUTS, analyze, fingerprint


class EffectsTests(unittest.TestCase):
    def setUp(self):
        cases = [{"id": "left", "prompt": "Name the color", "expected": "blue"},
                 {"id": "right", "prompt": "Describe a cloud"}]
        self.roster = dict(schema=1, cases=cases)
        meta = dict(cases_sha256=fingerprint(cases), generation=dict(do_sample=False, num_beams=1),
                    caps=[4, 8], seeds=[0, 1], batch_size=2)
        arms = {name: dict(status="collected", template_sha256=fingerprint("template"))
                for name in ("stock", "roundtrip", "edited")}
        rows = []
        for key, layout, cap, seed in product(("left", "right"), LAYOUTS, meta["caps"], meta["seeds"]):
            group = [key] if layout == "singleton" else ["left", "right"]
            item = dict(group_case_ids=group, group_input_sha256=fingerprint(group),
                        input_sha256=fingerprint(key), padded_input_sha256=fingerprint([layout, key]),
                        generated_tokens=2, blank=False, text="blue", text_sha256=fingerprint("blue"),
                        termination="eos", output_sha256=fingerprint([3, 4]))
            rows.append(dict(id=key, layout=layout, max_new_tokens=cap, seed=seed,
                             arms={arm: item.copy() for arm in arms}))
        self.report = dict(schema=1, metadata=meta, arms=arms, rows=rows)

    def score(self):
        return analyze(self.report, self.roster)["arms"]["edited"]

    def test_layout_loss_is_not_a_limit_effect(self):
        for row in self.report["rows"]:
            if row["id"] == "left" and row["layout"] == "padded":
                row["arms"]["edited"].update(text="", blank=True, text_sha256=fingerprint(""),
                                               output_sha256=fingerprint([4]), generated_tokens=1)
        counts = self.score()["counts"]
        self.assertEqual(counts["batch_at_4"], {"lost": 1, "unchanged": 1})
        self.assertEqual(counts["extend_padded"], {"unchanged": 2})

    def test_unstable_repeat_is_never_a_gain(self):
        self.report["rows"][0]["arms"]["edited"]["output_sha256"] = fingerprint([5, 4])
        counts = self.score()["counts"]
        self.assertEqual(counts["batch_at_4"]["unresolved"], 1)
        self.assertEqual(counts["extend_singleton"]["unresolved"], 1)

    def test_truncation_is_separate_from_wording(self):
        for row in self.report["rows"]:
            if row["id"] == "right" and row["max_new_tokens"] == 4:
                row["arms"]["edited"].update(termination="token_limit", generated_tokens=4)
        self.assertEqual(self.score()["counts"]["extend_padded"]["stopping_changed"], 1)

    def test_bad_control_or_input_rejects_grid(self):
        for key in ("output_sha256", "group_input_sha256", "input_sha256", "padded_input_sha256", "text"):
            with self.subTest(key=key):
                item = self.report["rows"][0]["arms"]["roundtrip"]
                previous = item[key]
                item[key] = fingerprint("different")
                with self.assertRaises(ValueError):
                    self.score()
                item[key] = previous

    def test_missing_repeat_or_duplicate_rejected(self):
        old = self.report["rows"].pop()
        with self.assertRaises(ValueError):
            self.score()
        self.report["rows"].extend([old, old])
        with self.assertRaises(ValueError):
            self.score()
