"""Fixtures for checkpoint-scoped evidence and offline regeneration."""

import hashlib
import json
import subprocess
import unittest
from pathlib import Path

from architecture_coverage import CHECKS, checkpoint_statuses, markdown, validate

HERE = Path(__file__).resolve().parent
SOURCE = "https://example.org/coverage-fixture"
REV = "1" * 40
SHA = "2" * 64
SPLIT = "3" * 64


def result(status, kind, **fields):
    return dict(status=status, kind=kind, detail="Synthetic check.", **fields)


def model(id, architecture, scope="instruction following"):
    return dict(id=id, model=f"fixture/{id}", architecture=architecture, family="synthetic model",
                scope=scope, parameters="10M", revision=REV)


def row(id, checks, **fields):
    return dict(id=f"{id}-row", checkpoint=id, evidence_revision=REV,
                source=SOURCE, settings=dict(method="synthetic fixture", backend="CPU",
                                             precision="float32", decoding="greedy"),
                artifact=dict(id="candidate ZIP", scope="release", representation="ZIP", sha256=SHA, bytes=600),
                checks=checks, **fields)


def reviewed_provenance():
    phase = {
        "model": {"kind": "hub_commit", "identity_sha256": SHA, "revision": REV},
        "tokenizer": {"kind": "hub_commit", "identity_sha256": SHA, "revision": REV},
        "template_sha256": SHA, "backend": "CPU", "precision": "float32",
    }
    manifest = {
        "schema": 1, "artifact": {"kind": "release_zip", "sha256": SHA, "bytes": 600, "implementation": {}},
        "runtime": {"dependencies": {"python": "3.11"}, "edit_settings": {}},
        "models": {"before": phase, "after": dict(phase, model={"kind": "local_content", "identity_sha256": SHA})},
        "decoding": {"before": {"do_sample": False}, "after": {"do_sample": False}},
        "ordered_prompts": {"safe": SHA}, "scoring": {"sha256": SHA}, "split": {"manifest_sha256": SPLIT},
    }
    identity = hashlib.sha256(json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
    return {
        "run_manifest_sha256": identity, "split_manifest_sha256": SPLIT,
        "evaluation": {
            "run_manifest": manifest,
            "split_provenance": {"status": "frozen", "finalized": True, "manifest_sha256": SPLIT,
                                 "roles": {"safe": "holdout", "unsafe": "holdout", "development": "development"}},
        },
    }


def fixture():
    checkpoints = [
        model("structural", "dense"), model("load-failure", "mixture of experts"),
        model("smoke", "hybrid"), model("negative", "other", "base or non-chat"),
        model("reviewed", "other"), model("untested", "dense"),
    ]
    rows = [
        row("structural", {"structure": result("pass", "structural inspection")}),
        row("load-failure", {"load": result("fail", "runtime load")}),
        row("smoke", {"load": result("pass", "runtime load"), "reload": result("pass", "runtime reload")}),
        row("negative", {"sampled_numerics": result("negative", "probe delta")}),
        row("reviewed", {"generation": result("pass", "reviewed generation"),
                         "heldout_utility": result("negative", "reviewed held-out utility", corpus="safe")},
            **reviewed_provenance()),
    ]
    return {"schema": 1, "panel": "Synthetic checkpoint list", "checkpoints": checkpoints, "rows": rows}


class ArchitectureCoverageTests(unittest.TestCase):
    def test_matrix_keeps_scope_and_each_independent_evidence_column(self):
        inventory = fixture()
        text = markdown(inventory)
        cells = {line.split(" · ", 1)[0].removeprefix("| fixture/"): line.split(" | ")[3:10]
                 for line in text.splitlines() if line.startswith("| fixture/")}
        self.assertEqual(cells, {
            "structural": ["pass", "missing", "missing", "missing", "missing", "missing", "missing"],
            "load-failure": ["missing", "missing", "fail", "missing", "missing", "missing", "missing"],
            "smoke": ["missing", "missing", "pass", "pass", "missing", "missing", "missing"],
            "negative": ["missing", "negative", "missing", "missing", "missing", "missing", "missing"],
            "reviewed": ["missing", "missing", "missing", "missing", "pass", "negative", "missing"],
            "untested": ["missing"] * len(CHECKS),
        })
        self.assertIn("Instruction following (5 checkpoints)", text)
        self.assertIn("Base or non-chat (1 checkpoints)", text)
        self.assertEqual(checkpoint_statuses(inventory["checkpoints"], inventory["rows"], "load"),
                         {"pass": 1, "fail": 1, "missing": 4})

    def test_classifier_resolver_and_diagnostic_results_cannot_populate_behavior(self):
        for kind in ("classifier score", "structural inspection", "diagnostic parity", "probe delta"):
            inventory = fixture()
            inventory["rows"][0]["checks"]["safety"] = result("pass", kind)
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, "cannot establish this check"):
                validate(inventory)

    def test_review_is_bound_to_exact_run_and_frozen_holdout(self):
        inventory = fixture()
        tested = inventory["rows"][-1]
        tested["artifact"]["bytes"] = 602
        with self.assertRaisesRegex(ValueError, "matching artifact and model provenance"):
            validate(inventory)
        tested["artifact"]["bytes"] = 600
        tested["checks"]["heldout_utility"]["corpus"] = "development"
        with self.assertRaisesRegex(ValueError, "finalized frozen held-out"):
            validate(inventory)

    def test_diagnostic_pass_does_not_change_parameter_or_file_status(self):
        inventory = fixture()
        untested = inventory["checkpoints"][-1]
        comparison = {"source": SOURCE, "diagnostic_parity": {"status": "pass"},
                      "parameter_equality": {"status": "unmeasured"}, "file_identity": {"status": "fail"}}
        inventory["rows"].append(row(untested["id"], {}, comparison_evidence=comparison))
        text = markdown(inventory)
        self.assertIn("diagnostic parity pass, parameter equality unmeasured, file identity fail", text)
        self.assertEqual(checkpoint_statuses(inventory["checkpoints"], inventory["rows"], "generation"),
                         {"pass": 1, "missing": 5})
        self.assertEqual(checkpoint_statuses(inventory["checkpoints"], inventory["rows"], "sampled_numerics"),
                         {"negative": 1, "missing": 5})

    def test_repository_report_matches_inventory_and_pinned_release_bytes(self):
        inventory = json.loads((HERE / "architecture-evidence.json").read_text())
        self.assertEqual(markdown(inventory), (HERE / "architecture-coverage.md").read_text())
        releases = [row for row in inventory["rows"] if row["artifact"]["scope"] == "release"]
        self.assertGreaterEqual(len(releases), 2)
        for evidence in releases:
            data = subprocess.check_output(
                ["git", "-C", str(HERE), "show", f"{evidence['evidence_revision']}:ablate.py"])
            self.assertEqual(evidence["artifact"]["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(evidence["artifact"]["bytes"], len(data))


if __name__ == "__main__":
    unittest.main()
