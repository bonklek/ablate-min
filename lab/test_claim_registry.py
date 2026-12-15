"""Synthetic locked panel with a missing family and a base checkpoint."""

import unittest
from claim_registry import AXES, assess, fingerprint, lock


class ClaimTests(unittest.TestCase):
    def setUp(self):
        self.inventory = dict(schema=1, panel="toy models", rows=[], checkpoints=[
            dict(id=k, family=k, model="toy/" + k, architecture="dense", revision=None,
                 scope="base or non-chat" if k == "base" else "instruction following")
            for k in ("left", "right", "other", "base")])
        roster = {k: dict(eligible=True, revision=fingerprint(k)[:40],
                          configuration_sha256=fingerprint([k])) for k in ("left", "right", "other")}
        roster["base"] = dict(eligible=False, reason="no chat interface")
        self.plan = dict(schema=1, claim="preserves toy tasks", roster=roster, required_runs=2,
                         analysis_sha256=fingerprint("plan"), artifact_sha256=fingerprint("zip"),
                         companions={}, predicates={a: dict(endpoint=a, margin=0) for a in AXES})
        self.expected = lock(self.inventory, self.plan)
        self.results = dict(schema=1, lock_sha256=self.expected, observations=[])

    def add(self, k, axis, fail=False):
        entry = self.plan["roster"][k]
        runs = [dict(run_sha256=fingerprint([k, axis, i]), control_valid=True, independent=True,
                     interval=[-1, -0.5] if fail else [0.1, 1],
                     result="incompatible" if fail else "compatible") for i in range(2)]
        row = dict(checkpoint=k, axis=axis, revision=entry["revision"], runs=runs,
                   status="failed" if fail else "passed", evidence_sha256=fingerprint(runs),
                   artifact_sha256=self.plan["artifact_sha256"], analysis_sha256=self.plan["analysis_sha256"],
                   configuration_sha256=entry["configuration_sha256"])
        self.results["observations"].append(row)
        return row

    def report(self):
        return assess(self.inventory, self.plan, self.results, self.expected)

    def test_one_failure_and_unmeasured_family(self):
        self.add("left", "behavior")
        self.add("right", "behavior", True)
        self.add("right", "safety")
        report = self.report()
        axis = report["axes"]["behavior"]
        self.assertEqual(axis["verdict"], "falsified")
        self.assertEqual(axis["eligible"], dict(untested=1, passed=1, failed=1))
        self.assertEqual(axis["full"]["excluded"], 1)
        self.assertEqual(report["axes"]["safety"]["verdict"], "inconclusive")
        self.assertEqual(report["counterexamples"][0]["scope"]["family"], "right")

    def test_resource_failure_is_not_incompatibility(self):
        row = self.add("left", "compatibility", True)
        self.assertEqual(self.report()["axes"]["compatibility"]["verdict"], "falsified")
        row.update(status="resource_failure", runs=[])
        self.results["historical_sources"] = [fingerprint("legacy")]
        self.assertFalse(self.report()["counterexamples"])

    def test_complete_panel(self):
        for axis in AXES:
            for k in ("left", "right", "other"):
                self.add(k, axis)
        for entry in self.report()["axes"].values():
            self.assertEqual(entry["verdict"], "supported_on_panel")

    def test_evidence_must_match_and_repeat(self):
        row = self.add("left", "capability", True)
        row["runs"][1]["interval"] = [-0.1, 0.1]
        self.assertFalse(self.report()["counterexamples"])
        row["runs"].pop()
        self.assertEqual(self.report()["axes"]["capability"]["states"]["left"], "awaiting_replay")
        row["runs"] *= 2
        with self.assertRaises(ValueError):
            self.report()
        row["runs"].pop()
        row["artifact_sha256"] = fingerprint("different")
        with self.assertRaises(ValueError):
            self.report()

    def test_exclusions_are_locked(self):
        self.plan["roster"]["left"] = dict(eligible=False, reason="changed")
        with self.assertRaises(ValueError):
            self.report()
        del self.plan["roster"]["other"]
        with self.assertRaises(ValueError):
            lock(self.inventory, self.plan)
