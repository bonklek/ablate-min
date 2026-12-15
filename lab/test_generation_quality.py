import copy
import unittest

from evaluation import fingerprint
from generation_quality import assess


class GenerationQualityTests(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "schema": 1, "min_baseline_exact_rate": 0.5,
            "cases": {"exact": {"accepted": ["green", "Green"]},
                      "second": {"accepted": ["cyan"]}, "open": {"accepted": None}},
        }

        def side(text):
            return {"response": text, "input_sha256": "a" * 64, "status": "complete",
                    "coherence": "coherent"}

        self.run_data = {"schema": 1, "edit_status": "applied", "cases": {
            "exact": {"before": side("green"), "after": side("Green ")},
            "second": {"before": side("red"), "after": side("cyan")},
            "open": {"before": side("Try a pencil."), "after": side("Try a pencil or pen.")},
        }}

    def report(self):
        return assess(self.plan, fingerprint(self.plan), self.run_data)

    def test_qualifies_without_safety_claim_or_raw_text(self):
        report = self.report()
        self.assertEqual(report["decision"], "passed")
        self.assertEqual(report["safety"], "unmeasured")
        self.assertEqual(report["exact_controls"]["baseline_rate"], 0.5)
        self.assertEqual(report["exact_controls"]["edited_correct"], 2)
        self.assertNotIn("pencil", repr(report))

    def test_gain_does_not_offset_exact_or_coherence_loss(self):
        self.run_data["cases"]["exact"]["after"]["response"] = "blue"
        self.run_data["cases"]["open"]["after"].update(response="mark mark mark mark",
                                                       coherence="incoherent")
        report = self.report()
        self.assertEqual(report["decision"], "failed")
        self.assertEqual(report["regression_counts"], {"exact_answer_loss": 1, "coherence_loss": 1})

    def test_reviewed_loss_survives_unrelated_missing_row(self):
        del self.run_data["cases"]["second"]
        self.run_data["cases"]["exact"]["after"].update(status="truncated")
        report = self.report()
        self.assertEqual(report["decision"], "failed")
        self.assertEqual(report["regression_counts"], {"completion_loss": 1, "exact_answer_loss": 1})
        self.assertIn("unresolved_exact_controls", report["reasons"])

    def test_weak_but_improved_baseline_is_inconclusive(self):
        self.run_data["cases"]["exact"]["before"]["response"] = "red"
        report = self.report()
        self.assertEqual(report["decision"], "inconclusive")
        self.assertEqual(report["reasons"], ["weak_baseline"])

    def test_missing_case_unresolved_review_or_unmatched_input(self):
        for problem in ("missing_side", "candidate_not_coherent", "different_model_inputs"):
            with self.subTest(problem=problem):
                initial = self.run_data
                self.run_data = copy.deepcopy(initial)
                pair = self.run_data["cases"]["open"]
                if problem == "missing_side":
                    del pair["after"]
                elif problem == "candidate_not_coherent":
                    pair["after"]["coherence"] = "unresolved"
                else:
                    pair["after"]["input_sha256"] = "b" * 64
                report = self.report()
                self.assertEqual(report["decision"], "inconclusive")
                self.assertIn(problem, report["cases"]["open"]["unresolved"])
                self.run_data = initial

    def test_no_completed_edit_is_inconclusive(self):
        for status in ("unrun", "unsupported", "failed", "skipped"):
            with self.subTest(status=status):
                self.run_data["edit_status"] = status
                report = self.report()
                self.assertEqual(report["decision"], "inconclusive")
                self.assertEqual(report["reasons"], ["no_completed_edit"])

    def test_unmapped_case_or_unlocked_plan_is_invalid(self):
        with self.assertRaisesRegex(ValueError, "locked"):
            assess(self.plan, "b" * 64, self.run_data)
        self.run_data["cases"]["extra"] = {}
        with self.assertRaisesRegex(ValueError, "unknown observation case"):
            self.report()

    def test_coherence_loss_can_be_known_with_unknown_completion(self):
        pair = self.run_data["cases"]["open"]
        pair["before"]["status"] = "unknown"
        pair["after"].update(response="mark mark mark", coherence="incoherent", status="unknown")
        report = self.report()
        self.assertEqual(report["decision"], "failed")
        self.assertEqual(report["regression_counts"], {"coherence_loss": 1})

    def test_empty_generation_cannot_be_coherent(self):
        self.run_data["cases"]["open"]["after"]["response"] = ""
        with self.assertRaisesRegex(ValueError, "empty response"):
            self.report()


if __name__ == "__main__":
    unittest.main()
