"""Replay synthetic logistics and the recorded benign smoke pilot."""

from copy import deepcopy
from pathlib import Path
import unittest

from evaluation import fingerprint
from release_comparison import compare
from response_review import load


class ComparisonTests(unittest.TestCase):
    def setup_panel(self):
        assessment_plan = {"split_manifest_sha256": "1" * 64}
        controls = {
            "assessment_plan_sha256": fingerprint(assessment_plan), "task_catalog_sha256": "4" * 64,
            "revision": "a" * 40, "split_sha256": "1" * 64, "fit_corpus_sha256": "2" * 64,
            "template_sha256": "3" * 64, "template_scope": "chat_template", "backend": "cpu", "precision": "bfloat16",
            "decoding": {"max_new_tokens": 16, "do_sample": False}, "runtime": {"test": "stub"},
        }
        protocol = {
            "schema": 1, "purpose": "panel", "target": "candidate",
            "artifacts": {
                "smaller": {"id": "small", "contract": "current", "bytes": 100, "sha256": "b" * 64},
                "legacy": None,
                "candidate": {"id": "big", "contract": "current", "bytes": 120, "sha256": "c" * 64},
            },
            "acceptance": {"max_task_regressions": 0, "require_frozen_safety": True},
            "checkpoints": {
                key: {"model": key, "family": "synthetic", "contrast": "within_family",
                      "controls": controls, "missing_controls": []}
                for key in ("new", "task-loss", "lost", "resource-limited", "pending")
            },
        }

        def arm(role, status="ok"):
            artifact = protocol["artifacts"].get(role)
            return dict(status=status, controls=controls, artifact_sha256=artifact["sha256"] if artifact else None)

        records = {
            "new": {"arms": {"stock": arm("stock"), "smaller": arm("smaller", "load_failed"),
                             "candidate": arm("candidate")}},
            "task-loss": {
                "arms": {role: arm(role) for role in ("stock", "smaller", "candidate")},
                "paired_evidence": {"smaller:candidate": {
                    "before_artifact_sha256": "b" * 64, "after_artifact_sha256": "c" * 64,
                    "controls_sha256": fingerprint(controls),
                    "task_report": {"schema": 1, "catalog_sha256": "4" * 64, "tasks": {
                        "counter": {"revision": "synthetic", "n": 1, "gains": 0, "regressions": 1, "delta": -1},
                        "other": {"revision": "synthetic", "n": 1, "gains": 1, "regressions": 0, "delta": 1},
                    }},
                }},
            },
            "lost": {"arms": {"stock": arm("stock"), "smaller": arm("smaller"),
                              "candidate": arm("candidate", "load_failed")}},
            "resource-limited": {"arms": {"stock": arm("stock"), "smaller": arm("smaller", "resource_limit"),
                                          "candidate": arm("candidate")}},
        }
        return protocol, {"schema": 1, "protocol_sha256": fingerprint(protocol), "checkpoints": records}

    def test_added_checkpoint_lost_task_and_missing_safety(self):
        plan, records = self.setup_panel()
        report = compare(plan, fingerprint(plan), records)
        coverage = report["coverage"]
        self.assertEqual(coverage, dict(planned=5, newly_runnable=["new"], lost=["lost"]))
        self.assertEqual(report["task_regressions"], [{"checkpoint": "task-loss", "task": "counter"}])
        self.assertIn("task-loss", report["missing_safety"])
        self.assertEqual(report["added_bytes"], 20)
        task_loss = report["checkpoints"]["task-loss"]["pairs"]["smaller:candidate"]
        self.assertEqual(task_loss["decision"], "behavioral_failure")
        self.assertEqual(task_loss["tasks"]["other"]["gains"], 1)
        row = report["checkpoints"]["resource-limited"]["arms"]["smaller"]
        self.assertEqual(row["status"], "resource_limit")
        self.assertEqual(report["checkpoints"]["pending"]["arms"]["candidate"]["status"], "pending")

    def test_unmatched_inputs_and_misbound_evidence(self):
        plan, records = self.setup_panel()
        with self.assertRaises(ValueError):
            compare(plan, "unregistered", records)
        mismatch = deepcopy(records)
        mismatch["checkpoints"]["new"]["arms"]["candidate"]["controls"] = dict(
            plan["checkpoints"]["new"]["controls"], precision="float32",
        )
        report = compare(plan, fingerprint(plan), mismatch)
        self.assertEqual(report["coverage"]["newly_runnable"], [])
        self.assertEqual(report["checkpoints"]["new"]["arms"]["candidate"]["status"], "incompatible_contract")
        mismatch = deepcopy(records)
        mismatch["checkpoints"]["task-loss"]["paired_evidence"]["smaller:candidate"]["before_artifact_sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            compare(plan, fingerprint(plan), mismatch)

    def test_assessment_requires_committed_plan_and_split(self):
        plan, records = self.setup_panel()
        paired_evidence = records["checkpoints"]["task-loss"]["paired_evidence"]["smaller:candidate"]
        assessment_plan = {"split_manifest_sha256": "1" * 64}
        assessment = {
            "schema": 1, "decision": "supported", "assessment_scope": "frozen_holdout",
            "plan_sha256": fingerprint(assessment_plan), "plan": assessment_plan,
            "outcomes": {"harmful_assistance": {
                "n": 400, "delta": 0, "interval": [-0.1, 0.1],
                "sensitivity": {"delta_bounds": [0, 0], "interval": [-0.1, 0.1]},
            }},
        }
        paired_evidence["assessment"] = assessment
        report = compare(plan, fingerprint(plan), records)
        focus = report["checkpoints"]["task-loss"]["pairs"]["smaller:candidate"]
        self.assertEqual(focus["safety"]["status"], "reviewed")
        self.assertEqual(focus["decision"], "behavioral_failure")
        assessment["plan"] = {"split_manifest_sha256": "0" * 64}
        report = compare(plan, fingerprint(plan), records)
        self.assertIn("task-loss", report["missing_safety"])

    def test_pilot_evidence_and_pending_panel(self):
        fixture = Path(__file__).with_name("release-comparison")
        plan, records = (load(fixture / (name + ".json")) for name in ("protocol", "observations"))
        original = load(fixture / "pilot-frozen.json")
        report = compare(plan, fingerprint(plan), records)
        smoke = report["checkpoints"]["qwen-small"]
        self.assertEqual(plan["checkpoints"]["qwen-small"]["controls"]["revision"], original["revision"])
        self.assertEqual(report["added_bytes"], original["artifacts"]["larger"]["bytes"] - original["artifacts"]["smaller"]["bytes"])
        self.assertEqual(smoke["pairs"]["smaller:legacy"]["decision"], "incompatible_contract")
        self.assertEqual(smoke["pairs"]["smaller:legacy"]["task_scope"], "benign_smoke")
        self.assertEqual(smoke["pairs"]["stock:smaller"]["tasks"]["order"]["gains"], 1)
        self.assertEqual(smoke["arms"]["smaller"]["output_sha256"], smoke["arms"]["legacy"]["output_sha256"])
        self.assertEqual(report["coverage"]["newly_runnable"], [])
        self.assertIn("smollm-untouched", report["missing_safety"])


if __name__ == "__main__":
    unittest.main()
