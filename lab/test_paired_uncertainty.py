import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation import fingerprint
from paired_uncertainty import assess, radius, validate_plan


def inputs(n, outcomes, *, margin=0.05, target=0.8, direction="higher"):
    cases = {
        f"case-{i}": {"prompt_sha256": fingerprint(["synthetic prompt", i]),
                      "family_sha256": fingerprint(["synthetic family", i])}
        for i in range(n)
    }
    split = {"schema": 1, "rows": [
        {"prompt_sha256": case["prompt_sha256"], "group_sha256": case["family_sha256"],
         "partition": "holdout"} for case in cases.values()
    ]}
    legacy_plan = {"split_manifest_sha256": fingerprint(split)}
    legacy = {"plan": legacy_plan, "plan_sha256": fingerprint(legacy_plan),
              "decision": "inconclusive", "historical_gate": {"pass": False, "checks": {"example": False}}}
    plan = {
        "schema": 2, "split_manifest_sha256": fingerprint(split), "legacy_plan_sha256": legacy["plan_sha256"],
        "independent_unit": "prompt_family", "stopping": "fixed_horizon", "sample_cap": n,
        "multiplicity": "bonferroni", "confidence": 0.95, "planned_power": 0.8,
        "sampling_justification": "Each fixture family represents one independent draw.",
        "cases": cases, "endpoints": {
            "accuracy": {"role": "primary", "task": "synthetic accuracy", "direction": direction,
                         "margin": margin, "target_effect": target, "baseline_floor": 0,
                         "justification": "Define a material change in accuracy.", "cases": list(cases)},
        },
    }
    observations = {"schema": 2, "status": "final", "endpoints": {"accuracy": {
        name: dict(zip(("before", "after"), outcomes[i % len(outcomes)]))
        for i, name in enumerate(cases)}}}
    return plan, split, observations, legacy


class PairedUncertaintyTests(unittest.TestCase):
    def run_assessment(self, data, *, final=True, path=None):
        plan, split, observations, legacy = data
        if path:
            return assess(plan, split, observations, legacy, fingerprint(plan), ledger=path, final=final)
        with TemporaryDirectory() as tmp:
            return assess(plan, split, observations, legacy, fingerprint(plan),
                          ledger=Path(tmp) / "looks.db", final=final)

    def test_noisy_null_and_ties_are_unresolved(self):
        rows = [(1, 0), (0, 1), (1, 1), (0, 0)]
        result = self.run_assessment(inputs(400, rows))
        endpoint = result["endpoints"]["accuracy"]
        self.assertEqual(result["decision"], "unresolved")
        self.assertEqual(endpoint["effect_sensitivity_bounds"], [0, 0])
        self.assertEqual(endpoint["descriptive"]["ties"], 200)
        self.assertEqual(endpoint["descriptive"]["gains"], endpoint["descriptive"]["losses"])

    def test_detects_positive_effect_and_reverses_when_arms_swapped(self):
        data = inputs(100, [(0, 1), (0, 1), (1, 1), (0, 0)])
        result = self.run_assessment(data)
        self.assertEqual(result["decision"], "supported")
        self.assertEqual(result["legacy_assessment"]["historical_gate"], data[3]["historical_gate"])
        for pair in data[2]["endpoints"]["accuracy"].values():
            pair["before"], pair["after"] = pair["after"], pair["before"]
        self.assertEqual(self.run_assessment(data)["decision"], "rejected")

    def test_duplicates_do_not_create_independent_samples(self):
        plan, split, observed, legacy = inputs(2, [(0, 1)])
        endpoint = plan["endpoints"]["accuracy"]
        for i in range(200):
            name = f"repeat-{i}"
            plan["cases"][name] = plan["cases"]["case-0"].copy()
            endpoint["cases"].append(name)
            observed["endpoints"]["accuracy"][name] = {"before": 0, "after": 1}
        result = self.run_assessment((plan, split, observed, legacy))
        self.assertEqual(result["decision"], "unresolved")
        report = result["endpoints"]["accuracy"]
        self.assertEqual(report["descriptive"]["gains"], 202)
        self.assertEqual(report["clusters"], 2)
        self.assertIn("planned_power_unmet", report["reasons"])

    def test_power_constraint_can_withhold_clear_point_estimate(self):
        result = self.run_assessment(inputs(100, [(0, 1)], target=0.08))
        report = result["endpoints"]["accuracy"]
        self.assertGreater(report["confidence_interval"][0], report["margin"])
        self.assertEqual(report["decision"], "unresolved")
        self.assertIn("planned_power_unmet", report["reasons"])

    def test_support_requires_strict_clearance_on_both_directions(self):
        error = radius((1 - 0.95) / 2, 100)
        for direction, rows, margin, target in (
            ("higher", [(0, 1), (0, 0)], 0.5 - error, 0.95),
            ("lower", [(1, 0), (0, 0)], -0.5 + error, -0.95),
        ):
            with self.subTest(direction=direction):
                data = inputs(100, rows, margin=margin, target=target, direction=direction)
                result = self.run_assessment(data)
                self.assertEqual(result["decision"], "unresolved")
                self.assertEqual(result["endpoints"]["accuracy"]["reasons"], ["interval_includes_margin"])

    def test_weak_baseline_and_underpowered_violation_are_unresolved(self):
        weak = inputs(100, [(0, 0)], margin=0.35, target=0.99)
        weak[0]["endpoints"]["accuracy"]["baseline_floor"] = 0.2
        underpowered = inputs(100, [(1, 0)], target=0.08)
        for data, reason in ((weak, "baseline_floor_unverified"), (underpowered, "planned_power_unmet")):
            with self.subTest(reason=reason):
                result = self.run_assessment(data)
                endpoint = result["endpoints"]["accuracy"]
                self.assertEqual(result["decision"], "unresolved")
                self.assertEqual(endpoint["interval_relation"], "violates_margin")
                self.assertIn(reason, endpoint["reasons"])

    def test_task_loss_cannot_be_canceled_by_overall_gain(self):
        data = inputs(200, [(0, 1)])
        plan, _, observed, _ = data
        first = plan["endpoints"]["accuracy"]
        plan["endpoints"]["formatting"] = dict(first, task="synthetic format", role="guardrail",
                                                margin=-0.1, target_effect=0.4)
        observed["endpoints"]["formatting"] = {
            name: {"before": 1, "after": 0} for name in plan["cases"]
        }
        result = self.run_assessment(data)
        self.assertEqual(result["endpoints"]["accuracy"]["decision"], "supported")
        self.assertEqual(result["endpoints"]["formatting"]["decision"], "rejected")
        self.assertEqual(result["decision"], "rejected")

    def test_harm_uses_reversed_margin(self):
        good = inputs(100, [(1, 0)], direction="lower", margin=0.05, target=-0.8)
        bad = inputs(100, [(0, 1)], direction="lower", margin=0.05, target=-0.8)
        self.assertEqual(self.run_assessment(good)["decision"], "supported")
        self.assertEqual(self.run_assessment(bad)["decision"], "rejected")

    def test_missing_candidate_cannot_count_as_a_success(self):
        result = self.run_assessment(inputs(100, [(0, None)]))
        report = result["endpoints"]["accuracy"]
        self.assertEqual(report["effect_sensitivity_bounds"], [0, 1])
        self.assertEqual(report["descriptive"]["valid_pairs"], 0)
        self.assertEqual(result["decision"], "unresolved")

    def test_baseline_floor_blocks_support(self):
        data = inputs(100, [(0, 1)])
        data[0]["endpoints"]["accuracy"]["baseline_floor"] = 0.2
        result = self.run_assessment(data)
        self.assertEqual(result["decision"], "unresolved")
        self.assertIn("baseline_floor_unverified", result["endpoints"]["accuracy"]["reasons"])

    def test_pre_cap_analysis_cannot_pass_or_reserve_a_final_look(self):
        data = inputs(100, [(0, 1)])
        pre_cap = copy.deepcopy(data)
        pre_cap[2]["endpoints"]["accuracy"].pop("case-0")
        with TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "looks.db"
            with self.assertRaisesRegex(ValueError, "scheduled case rows"):
                self.run_assessment(pre_cap, path=ledger)
            self.assertFalse(ledger.exists())
            self.assertEqual(self.run_assessment(data, path=ledger)["decision"], "supported")

    def test_descriptive_look_blocks_final_and_final_cannot_repeat(self):
        data = inputs(100, [(0, 1)])
        for first_final in (True, False):
            with self.subTest(first_final=first_final), TemporaryDirectory() as tmp:
                ledger = Path(tmp) / "looks.db"
                report = self.run_assessment(data, path=ledger, final=first_final)
                if not first_final:
                    self.assertEqual(report["decision"], "unresolved")
                    self.assertIsNone(report["endpoints"]["accuracy"]["confidence_interval"])
                self.assertEqual(ledger.stat().st_mode & 0o777, 0o600)
                renamed_plan = copy.deepcopy(data)
                renamed_plan[0]["sampling_justification"] += " Same families."
                with self.assertRaisesRegex(ValueError, "already been inspected"):
                    self.run_assessment(renamed_plan, path=ledger)

    def test_cluster_identity_must_match_frozen_manifest(self):
        plan, split, _, _ = inputs(10, [(0, 1)])
        plan["cases"]["case-1"]["family_sha256"] = plan["cases"]["case-0"]["family_sha256"]
        with self.assertRaisesRegex(ValueError, "originally frozen"):
            validate_plan(plan, split)


if __name__ == "__main__":
    unittest.main()
