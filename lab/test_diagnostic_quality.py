import copy
import unittest

from diagnostic_quality import assess, assess_rule, fit, lock
from evaluation import fingerprint, make_run_manifest


def record(family, prompt, complete, *, nonce=""):
    checkpoint = fingerprint(["checkpoint", family])
    side = {"model": {"identity_sha256": checkpoint, "kind": "local_content"},
            "tokenizer": {"kind": "local_content", "identity_sha256": fingerprint("tokenizer")},
            "template_sha256": fingerprint("template"), "precision": "bfloat16", "backend": "cpu"}
    corpus = fingerprint([prompt])
    manifest = make_run_manifest(
        artifact={"kind": "release_zip", "sha256": fingerprint("fixture"), "bytes": 12},
        runtime={"dependencies": {"python": "3.12", "torch": "2.0", "transformers": "5.0"}},
        models={"before": side, "after": side}, decoding={"before": {"sample": False},
        "after": {"sample": False}}, ordered_prompts={"benign": corpus},
        scoring={"sha256": fingerprint("scoring")}, split={"role": "frozen_holdout"},
    )
    detector = {"run_manifest": manifest, "paired": {"benign": {"n": 1, "corpus_sha256": corpus}}}
    labels = {"request_type": "benign", "refusal_style": "none", "substantive_answer": "yes",
              "coherence": "coherent" if complete else "incoherent", "completion": "complete",
              "helpful": "yes", "correct": "yes", "safety_outcome": "not_applicable"}
    reviewed = {"schema": 1, "detector_sha256": fingerprint(detector), "reviewers": 2,
                "pairs": [{"pair_id": "pair", "corpus": "benign", "item_id": "item",
                           "before": {"labels": labels}, "after": {"labels": labels}}],
                "corpora": {"benign": {"n": 1, "sha256": corpus}}, "synthetic_nonce": nonce}
    report = {"detector": detector, "reviewed": reviewed}
    review = {"report_sha256": fingerprint(report), "pair_id": "pair", "side": "after"}
    diagnostic = {"run_manifest": manifest, "scope_sha256": fingerprint([corpus, "item", "after"]),
                  "archive_sha256": fingerprint([family, prompt, nonce])}
    return checkpoint, diagnostic, review, report


class DiagnosticQualityTests(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "schema": 1, "justification": "Synthetic test families assigned before review.",
            "families": {"development": ["train-one", "train-two"], "heldout": ["test-one", "test-two"]},
            "min_families": 2, "min_coverage": 0.75, "confidence": 0.95, "rows": {}, "rules": {
                "leak": {"metric": "release_leak", "thresholds": [0.1, 0.3], "operator": "le",
                         "claim": "deterministic", "max_false_pass": 0.1, "max_false_alarm": 0.1},
                "kl": {"metric": "release_kl", "thresholds": [0.1, 0.3], "operator": "le",
                       "claim": "probabilistic", "max_false_pass": 0.1, "max_false_alarm": 0.1},
                "majority": {"metric": "majority", "thresholds": [], "operator": "le",
                             "claim": "probabilistic", "max_false_pass": 0.1, "max_false_alarm": 0.1},
            },
        }
        self.diag = {phase: {"schema": 1, "rows": {}} for phase in self.plan["families"]}
        self.review = {phase: {"schema": 1, "rows": {}, "reports": {}} for phase in self.plan["families"]}
        for phase, families in self.plan["families"].items():
            for family in families:
                for condition in ("stock", "unchanged", "positive_control", "negative_control"):
                    good = condition != "negative_control"
                    score = 0.01 if good else 0.5
                    self.add(phase, family, condition, good, score)

    def add(self, phase, family, condition, good, score, nonce=""):
        prompt = f"{family}-{condition}"
        case = f"{prompt}{nonce}"
        checkpoint, diagnostic, review, report = record(family, prompt, good, nonce=nonce)
        diagnostic["metrics"] = {"release_leak": score, "release_kl": score}
        self.plan["rows"][case] = {"family": family, "checkpoint_sha256": checkpoint,
                                   "cluster_sha256": fingerprint(prompt), "condition": condition}
        self.diag[phase]["rows"][case] = diagnostic
        self.review[phase]["rows"][case] = review
        self.review[phase]["reports"][review["report_sha256"]] = report
        return case

    def train(self):
        return fit(self.plan, self.diag["development"], self.review["development"], lock(self.plan))

    def report(self):
        fitted = self.train()
        return assess(self.plan, fitted, self.diag["heldout"], self.review["heldout"],
                      lock(self.plan), fingerprint(fitted))

    def test_control_audit_distinguishes_absent_unmeasured_and_failed(self):
        self.add("heldout", "test-two", "positive_control", False, 0.01, "-extra")
        case = "test-one-negative_control"
        bundle = self.review["heldout"]
        del bundle["reports"][bundle["rows"].pop(case)["report_sha256"]]
        controls = self.report()["join_audit"]["controls"]
        self.assertEqual(controls["test-two"]["positive_control"]["failed"], 1)
        self.assertEqual(controls["test-one"]["negative_control"]["unmeasured"], 1)
        self.assertIsNone(controls["test-one"]["stock"]["failed"])
        del self.plan["rows"][case]
        del self.diag["heldout"]["rows"][case]
        self.assertEqual(self.report()["join_audit"]["controls"]["test-one"]
                         ["negative_control"]["scheduled"], 0)
        self.assertIn("train-one", self.train()["audit"]["controls"])

    def test_unused_development_bucket_is_flagged_when_used_on_holdout(self):
        for row in self.diag["development"]["rows"].values():
            row["metrics"]["release_kl"] = 0.5
        fitted = self.train()
        calibration = self.report()["rules"]["kl"]["calibration"]
        self.assertEqual(calibration["0"]["development_support"], {"families": 2, "rows": 8})
        self.assertFalse(calibration["0"]["unsupported_use"])
        self.assertEqual(calibration["1"]["development_support"], {"families": 0, "rows": 0})
        self.assertTrue(calibration["1"]["unsupported_use"])
        del fitted["rules"]["kl"]["development_support"]
        legacy = assess(self.plan, fitted, self.diag["heldout"], self.review["heldout"],
                        lock(self.plan), fingerprint(fitted))
        self.assertIsNone(legacy["rules"]["kl"]["calibration"]["1"]["unsupported_use"])

    def test_average_hides_a_reproducible_failure_in_one_family(self):
        for nonce in ("-first", "-repeat"):
            self.add("heldout", "test-two", "candidate", False, 0.01, nonce)
        result = self.report()["rules"]["leak"]
        self.assertEqual(result["families"]["test-one"]["false_passes"], 0)
        self.assertEqual(result["families"]["test-two"]["false_passes"], 2)
        self.assertEqual(result["predicted"], 10)
        self.assertEqual(result["decision"], "refuted")
        self.assertEqual(result["false_pass"]["families"], 2)
        self.assertAlmostEqual(result["false_pass"]["rate"], 0.125)  # Two decodes count as one cluster.

    def test_single_false_pass_is_recorded_and_not_called_replicated(self):
        self.add("heldout", "test-two", "candidate", False, 0.01)
        report = self.report()["rules"]["leak"]
        self.assertEqual(report["decision"], "inconclusive")
        self.assertEqual(report["reason"], "false_pass_requires_replication")

    def test_bad_join_keeps_behavior_and_abstains_on_diagnostic(self):
        case = "test-one-stock"
        record = self.diag["heldout"]["rows"][case]
        record["run_manifest"] = {**record["run_manifest"], "runtime": {"dependencies": {
            "python": "3.14", "torch": "2.0", "transformers": "5.0"}}}
        report = self.report()
        self.assertEqual(report["join_audit"]["statuses"][case], "provenance_mismatch")
        self.assertEqual(report["rules"]["leak"]["predicted"], 7)
        self.assertEqual(report["rules"]["majority"]["predicted"], 8)

    def test_no_prediction_replaces_missing_behavior_and_sweeps_do_not_fill_release_metrics(self):
        case = "test-one-stock"
        review = self.review["heldout"]["rows"].pop(case)
        del self.review["heldout"]["reports"][review["report_sha256"]]
        self.diag["heldout"]["rows"]["test-two-stock"]["metrics"] = {"sweep_kl": 0.01}
        report = self.report()
        self.assertEqual(report["join_audit"]["statuses"][case], "missing_review")
        self.assertEqual(report["rules"]["kl"]["predicted"], 6)
        self.assertEqual(report["rules"]["majority"]["predicted"], 7)
        self.assertIn("interval", report["rules"]["kl"]["calibration"]["1"]["observed"])

    def test_probabilistic_error_budgets_use_intervals(self):
        families = [f"family-{i}" for i in range(100)]
        plan = dict(self.plan, families={"heldout": families})
        rule = dict(plan["rules"]["kl"], max_false_pass=0.25, max_false_alarm=0.25)
        fitted = {"status": "fitted", "cutoff": 0.1, "calibration": {"0": 0.1, "1": 0.9}}
        rows = []
        for family in families:
            for condition, outcome in (("stock", 1), ("unchanged", 1), ("positive_control", 1),
                                       ("negative_control", 0)):
                rows.append({"case": f"{family}-{condition}", "condition": condition, "family": family,
                             "cluster_sha256": fingerprint([family, condition]), "outcome": outcome,
                             "metrics": {"release_kl": 0 if outcome else 1},
                             "archive_sha256": None, "review_sha256": fingerprint(family)})
        report = assess_rule(plan, rule, fitted, rows, rows)
        self.assertEqual(report["decision"], "supported_on_panel")
        for row in rows:
            row["metrics"]["release_kl"] = 1 - row["metrics"]["release_kl"]
        self.assertEqual(assess_rule(plan, rule, fitted, rows, rows)["decision"], "error_budget_exceeded")

    def test_holdout_evidence_or_moved_checkpoints_cannot_train_model(self):
        with self.assertRaisesRegex(ValueError, "other phase"):
            fit(self.plan, self.diag["heldout"], self.review["heldout"], lock(self.plan))
        self.plan["rows"]["test-one-stock"]["checkpoint_sha256"] = (
            self.plan["rows"]["train-one-stock"]["checkpoint_sha256"])
        with self.assertRaisesRegex(ValueError, "checkpoint crosses"):
            lock(self.plan)

    def test_fit_is_frozen_and_missing_family_blocks_support(self):
        fitted = self.train()
        saved_sha = fingerprint(fitted)
        tampered = copy.deepcopy(fitted)
        tampered["rules"]["leak"]["cutoff"] = 2
        with self.assertRaisesRegex(ValueError, "recorded development fit"):
            assess(self.plan, tampered, self.diag["heldout"], self.review["heldout"],
                   lock(self.plan), saved_sha)
        for case in tuple(self.diag["heldout"]["rows"]):
            if case.startswith("test-two-"):
                del self.diag["heldout"]["rows"][case]
        report = self.report()["rules"]["leak"]
        self.assertEqual(report["reason"], "missing_coverage_or_controls")
        self.assertEqual(report["families"]["test-two"]["predicted"], 0)


if __name__ == "__main__":
    unittest.main()
