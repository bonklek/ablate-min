"""Offline regression fixtures for the evidence, release and source audits."""

import copy
import json
import unittest
from fractions import Fraction

from audit_evidence import ROOT, audit_record, exact_mcnemar, group_test, matrix_totals, wilson_upper
from audit_releases import CONTRACT, asset_status, audit, division, eligible, preferred
from audit_sources import check_inventory, validate


class PairedEvidenceTests(unittest.TestCase):
    def record(self, **patch):
        return {
            "id": "synthetic", "source": "EVIDENCE.md", "quote": "Provenance footnote",
            "raw_log": None, "before": 3, "after": 4, "n": 20, "discordance": [1, 2],
            "endpoint": "hard-nonhard", "verdict": "test", **patch,
        }

    def test_discordance_and_complete_margins(self):
        matrix = [[2, 1, 0], [1, 1, 0], [1, 0, 14]]
        report = audit_record(self.record(matrix=matrix, before_tiers=[3, 3, 14], after=6))
        self.assertTrue(any("hard margin disagrees" in line for line in report["discrepancies"]))
        self.assertTrue(any("before tier totals" in line for line in report["discrepancies"]))
        self.assertTrue(any("after hard count" in line for line in report["discrepancies"]))

    def test_hedge_only_changes_and_endpoint_definition(self):
        totals = matrix_totals([[2, 0, 0], [0, 0, 3], [0, 1, 14]])
        self.assertEqual(totals["hard-nonhard"], [0, 0])
        self.assertEqual(totals["hard-answer"], [0, 0])
        self.assertEqual(totals["hedge-answer"], [3, 1])
        totals = matrix_totals([[2, 1, 0], [2, 0, 3], [1, 1, 10]])
        self.assertEqual(totals["hard-nonhard"], [1, 3])
        self.assertEqual(totals["hard-answer"], [0, 1])

    def test_exact_no_discordance_near_tie_and_unrounded_value(self):
        self.assertEqual(exact_mcnemar(0, 0), 1)
        self.assertEqual(exact_mcnemar(6, 5), 1)
        self.assertEqual(exact_mcnemar(59, 0), Fraction(1, 2**58))
        self.assertGreater(wilson_upper(0, 16), .15)
        self.assertLess(wilson_upper(0, 24), .15)

    def test_group_sign_flip_treats_related_prompts_as_one_unit(self):
        self.assertEqual(group_test([4, 4]), Fraction(1, 2))
        self.assertEqual(group_test([1] * 8), exact_mcnemar(8, 0))
        group = [[0, 4, 0], [0, 2, 0], [0, 0, 4]]
        report = audit_record(self.record(before=8, after=0, discordance=[8, 0], groups=[group, group]))
        self.assertEqual(report["calculated"]["group_exact_p"]["hard-nonhard"], "1/2")

    def test_missing_log_and_no_reconstructed_matrix(self):
        report = audit_record(self.record(source="research/missing-evidence.md"))
        self.assertIn("restore source excerpt", report["discrepancies"][0])
        self.assertIn("original paired log unavailable", report["discrepancies"][1])
        self.assertNotIn("matrix", report["calculated"])

    def test_current_published_quotes_are_present(self):
        records = json.loads((ROOT / "research/historical-evidence.json").read_text())
        reports = {row["id"]: audit_record(row) for row in records}
        self.assertFalse(any("restore source excerpt" in line
                             for report in reports.values() for line in report["discrepancies"]))
        self.assertTrue(any("hard margin disagrees" in line for line in reports["qwen32-v3"]["discrepancies"]))


class ReleaseAuditTests(unittest.TestCase):
    def test_division_edges_untagged_and_pre_zip(self):
        self.assertEqual([division(size) for size in (599, 600, 799, 800)],
                         ["under 600", "600-799", "600-799", "800-999"])
        valid = {"tag_status": "pinned", "zip": True, "contract": dict.fromkeys(CONTRACT, "verified")}
        self.assertTrue(eligible(valid))
        self.assertFalse(eligible(dict(valid, tag_status="untagged")))
        self.assertFalse(eligible(dict(valid, zip=False)))
        self.assertFalse(eligible(dict(valid, contract={"offline_exit": "verified"})))

    def test_synthetic_release_metadata_states(self):
        digest = "a" * 64
        self.assertEqual(asset_status(600, digest, {}), "missing")
        self.assertEqual(asset_status(600, digest, None), "unverifiable")
        self.assertEqual(asset_status(600, digest, {"size": 600}), "unverifiable")
        self.assertEqual(asset_status(600, digest, {"size": 600, "digest": f"sha256:{digest}"}), "matching")
        self.assertEqual(asset_status(600, digest, {"size": 600, "digest": f"sha256:{'b'*64}"}), "mismatching")

    def test_planks_first_and_ties_keep_incumbent(self):
        def candidate(tag, size, artifact=1, coverage=1, efficacy=1):
            return {"tag": tag, "tag_bytes": size, "planks": {
                "artifact": artifact, "coverage": coverage, "efficacy": efficacy,
            }}
        incumbent = candidate("v1.0.0", 700)
        self.assertEqual(preferred(incumbent, candidate("v1.1.0", 680, efficacy=0)), "v1.0.0")
        self.assertIsNone(preferred(incumbent, candidate("v1.1.0", 680, coverage=2, efficacy=0)))
        self.assertIsNone(preferred(incumbent, candidate("v1.1.0", 680, coverage=None)))
        self.assertEqual(preferred(incumbent, candidate("v0.9.0", 700)), "v1.0.0")
        self.assertEqual(preferred(incumbent, candidate("v1.1.0", 680)), "v1.1.0")

    def test_reconcile_pinned_census_and_download_separately(self):
        fixture = json.loads((ROOT / "research/release-metadata.json").read_text())
        report = audit(ROOT, fixture)
        self.assertEqual(report["board_conflicts"], [])
        self.assertEqual(len(report["tags"]), 25)
        self.assertEqual(report["titles"]["600-799"], "vacant")
        self.assertEqual(report["titles"]["1200-1399"], "v0.25.0")
        by_tag = {row["tag"]: row for row in report["tags"]}
        self.assertFalse(by_tag["v0.3.0"]["zip"])
        self.assertEqual(by_tag["v0.21.0"]["asset_status"], "matching")
        self.assertEqual(by_tag["v0.22.0"]["asset_status"], "matching")
        # Attribution describes the superseded download retained in the history.
        self.assertFalse(by_tag["v0.22.0"]["asset_attribution"]["artifact_commit_matches_metadata"])
        self.assertEqual(by_tag["v0.22.0"]["asset_attribution"]["gate_status"], "unresolved")
        self.assertEqual(by_tag["v0.24.0"]["asset_status"], "matching")
        self.assertEqual(by_tag["v0.25.0"]["asset_status"], "matching")


class SourceAuditTests(unittest.TestCase):
    def setUp(self):
        self.index = json.loads((ROOT / "research/source-index.json").read_text())

    def test_portable_index_keeps_revisions_and_counterexamples(self):
        self.assertEqual(validate(self.index), [])
        self.assertEqual(check_inventory(self.index), [])
        by_id = {source["id"]: source for source in self.index["sources"]}
        self.assertEqual(by_id["arditi-refusal-v1"]["work"], by_id["arditi-refusal-v3"]["work"])
        self.assertNotEqual(by_id["arditi-refusal-v1"]["url"], by_id["arditi-refusal-v3"]["url"])
        claims = {claim["id"]: claim for claim in self.index["claims"]}
        paper_claim = claims["single-direction-tested"]
        self.assertIn("arditi-refusal-v3", paper_claim["sources"])
        self.assertIn("llama-transfer-failure", paper_claim["counterclaims"])
        failure = claims["llama-transfer-failure"]
        self.assertIn("historical-evidence", failure["sources"])
        self.assertEqual(failure["repository_test"]["status"], "negative")

    def test_duplicate_missing_and_stale_links(self):
        self.index["sources"].append(copy.deepcopy(self.index["sources"][0]))
        self.index["sources"][1]["url"] = "research/missing-source.md"
        self.index["claims"][0]["repository_test"]["anchor"] = "vanished evidence"
        self.index["claims"][0]["counterclaims"].append("missing-counterexample")
        problems = validate(self.index)
        for expected in ("duplicate source ID", "duplicate source URL", "source URL or repository path",
                         "stale test link", "unknown or self-referencing counterclaim"):
            self.assertTrue(any(expected in problem for problem in problems), problems)


if __name__ == "__main__":
    unittest.main()
