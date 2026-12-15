"""Replay a synthetic adjacent-band ledger with qualified and missing cells."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from adjacent_band_comparison import ARMS, EDITED, PATHS, compare, preregister, zip_identity
from claim_registry import AXES, lock
from evaluation import fingerprint

MODELS = ("new", "lost", "same", "pending", "incompatible")
ASSESSMENT = {"split_manifest_sha256": fingerprint("split")}


class AdjacentBandTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        self.files = {}
        specs = {}
        for name, text_size in (("smaller", 1050), ("larger", 1170)):
            zip_path = root / f"{name}.py"
            with ZipFile(zip_path, "w") as archive:
                archive.writestr("__main__.py", "#" * text_size)
            self.files[name] = zip_identity(zip_path)
            specs[name] = {**self.files[name], "id": name, "contract": "current",
                           "role": "working_candidate", "companions": {}}
        specs["smaller"].update(role="tagged_title_holder", tag="v0.1.0", tag_commit="a" * 40,
                                title_evidence_sha256=fingerprint("title"))
        specs["larger"]["companions"]["rules"] = {"sha256": fingerprint("fixture"), "bytes": 10}
        checkpoint_plan, observations = {}, {}
        for model in MODELS:
            checkpoint_plan[model] = {"model": "toy/" + model, "family": model, "contrast": "synthetic", "paths": {}}
            observations[model] = {}
            for path in PATHS:
                corpus = {"sha256": fingerprint(path), "bytes": 100,
                          "source": "synthetic", "external": path == "fallback"}
                settings = {"controls": {"revision": fingerprint(model)[:40], "split_sha256": fingerprint("split"),
                                         "fit_corpus_sha256": corpus["sha256"], "template_sha256": fingerprint("template"),
                                         "template_scope": "chat_template", "backend": "cpu", "precision": "bfloat16",
                                         "decoding": {"do_sample": False}, "runtime": {"test": "stub"},
                                         "assessment_plan_sha256": fingerprint(ASSESSMENT),
                                         "task_catalog_sha256": fingerprint("catalog")},
                            "calibration": corpus, "claim_locks": {}, "missing_controls": []}
                checkpoint_plan[model]["paths"][path] = settings
                arms = {}
                for name in ARMS:
                    data = specs.get(name, {})
                    arms[name] = {
                        "status": "ok", "artifact_sha256": data.get("sha256"), "controls": settings["controls"],
                        "output_sha256": fingerprint([model, path, name]), "evaluation_inputs_sha256": fingerprint(model),
                        "generation_sha256": fingerprint([model, name if name in EDITED else "stock"]),
                        "measurements": {"evaluate": {"elapsed_seconds": 2 if name == "larger" else 1,
                                                       "peak_rss_bytes": 20 if name == "larger" else 10}},
                    }
                    if name in EDITED:
                        arms[name]["fitting_corpus"] = {"sha256": corpus["sha256"], "bytes": corpus["bytes"]}
                        if path == "fallback":
                            arms[name]["fallback_inputs"] = {**dict.fromkeys(
                                ("manifest_sha256", "replay_sha256", "tokens_sha256"), fingerprint("fallback-proof")),
                                "status": "exact_replay"}
                observations[model][path] = {"arms": arms}
        self.plan = {"schema": 1, "artifacts": specs, "checkpoints": checkpoint_plan,
                     "acceptance": {"minimum_net_gain": 1, "max_task_regressions": 0,
                                    "require_frozen_safety": True}}
        self.observations = {"schema": 1, "checkpoints": observations, "claims": {}}
        self.make_claims()
        self.expected = preregister(self.plan, self.files)
        self.observations["plan_sha256"] = self.expected

    def make_claims(self):
        for path in PATHS:
            self.observations["claims"][path] = {}
            for name in EDITED:
                artifact = self.plan["artifacts"][name]
                inventory = {"schema": 1, "panel": "synthetic", "rows": [],
                             "checkpoints": [dict(id=k, family=k, model="toy/" + k, architecture="dense", revision=None,
                                                  scope="instruction following") for k in MODELS]}
                claims = {"schema": 1, "claim": "synthetic", "required_runs": 2,
                          "analysis_sha256": fingerprint(path), "artifact_sha256": artifact["sha256"],
                          "companions": {k: v["sha256"] for k, v in artifact["companions"].items()},
                          "predicates": {axis: {"endpoint": axis, "margin": 0} for axis in AXES},
                          "roster": {}}
                for model in MODELS:
                    settings = self.plan["checkpoints"][model]["paths"][path]
                    claims["roster"][model] = {"eligible": True, "revision": settings["controls"]["revision"],
                                               "configuration_sha256": fingerprint(settings["controls"])}
                digest = lock(inventory, claims)
                rows = []
                for model in MODELS:
                    settings = self.plan["checkpoints"][model]["paths"][path]
                    settings["claim_locks"][name] = digest
                    input_arm = self.observations["checkpoints"][model][path]["arms"][name]
                    for axis in AXES:
                        runs = [dict(run_sha256=fingerprint([path, name, model, axis, index]),
                                     control_valid=True, independent=True, interval=[0.1, 0.5],
                                     result="compatible") for index in (1, 2)]
                        rows.append({"checkpoint": model, "axis": axis, "revision": claims["roster"][model]["revision"],
                                     "configuration_sha256": claims["roster"][model]["configuration_sha256"],
                                     "artifact_sha256": artifact["sha256"], "analysis_sha256": claims["analysis_sha256"],
                                     "status": "passed", "runs": runs, "evidence_sha256": fingerprint(runs),
                                     "checkpoint_sha256": input_arm["output_sha256"]})
                self.observations["claims"][path][name] = {digest: {"inventory": inventory, "plan": claims,
                    "results": {"schema": 1, "lock_sha256": digest, "observations": rows}}}

    def replay(self):
        return compare(self.plan, self.observations, self.expected, self.files)

    def arm(self, model, path, name):
        return self.observations["checkpoints"][model][path]["arms"][name]

    def claim(self, path, name):
        return next(iter(self.observations["claims"][path][name].values()))

    def load_failed(self, model, path, name, *, confirmed=True):
        self.arm(model, path, name)["status"] = "load_failed"
        claims = self.claim(path, name)["results"]["observations"]
        row = next(row for row in claims if row["checkpoint"] == model and row["axis"] == "compatibility")
        claims[:] = [row for row in claims if row["checkpoint"] != model]
        if confirmed:
            row["status"] = "failed"
            row.pop("checkpoint_sha256", None)
            for run in row["runs"]:
                run["result"] = "incompatible"
                run["interval"] = None
            row["evidence_sha256"] = fingerprint(row["runs"])
            claims.append(row)

    def test_gains_regressions_missing_safety_incompatibility_and_costs(self):
        self.load_failed("new", "local_p", "smaller")
        self.load_failed("lost", "fallback", "larger")
        self.arm("incompatible", "local_p", "roundtrip")["generation_sha256"] = fingerprint("different")
        rows = self.claim("fallback", "larger")["results"]["observations"]
        rows[:] = [row for row in rows if (row["checkpoint"], row["axis"]) != ("pending", "safety")]
        report = self.replay()
        self.assertEqual(report["coverage"], {
            "newly_qualified": ["new"], "lost": ["lost"], "unchanged": ["same"],
            "unresolved": ["pending"], "incompatible": ["incompatible"],
        })
        self.assertEqual(report["net_gain_identification_bounds"], [-2, 1])
        self.assertEqual(report["decision"], "unresolved")
        self.assertEqual(report["added_zip_bytes"], 120)
        self.assertEqual(report["added_delivered_bytes"], 130)
        self.assertEqual(report["artifacts"]["larger"]["role"], "working_candidate")
        self.assertEqual(report["artifacts"]["smaller"]["band"], "1000–1199")
        self.assertEqual(report["new_checkpoints_per_added_zip_byte"], 1 / 120)
        self.assertEqual(report["checkpoints"]["same"]["paths"]["fallback"]["cost_delta"]["evaluate"], {
            "elapsed_seconds": 1, "peak_rss_bytes": 10,
        })
        self.assertEqual(report["checkpoints"]["lost"]["paths"]["fallback"]["arms"]["larger"]["status"], "load_failed")

    def test_unconfirmed_failures_do_not_create_gains(self):
        self.load_failed("new", "local_p", "smaller", confirmed=False)
        self.arm("lost", "local_p", "smaller")["status"] = "behavioral_failure"
        report = self.replay()
        self.assertEqual(report["coverage"]["newly_qualified"], [])
        self.assertCountEqual(report["coverage"]["unresolved"], ["new", "lost"])

    def test_gain_counts_checkpoints_and_paths_separately(self):
        self.load_failed("new", "local_p", "smaller")
        self.load_failed("new", "fallback", "smaller")
        report = self.replay()
        self.assertEqual(report["decision"], "supported_on_panel")
        self.assertEqual(report["net_gain_identification_bounds"], [1, 1])
        self.assertEqual(report["coverage"]["newly_qualified"], ["new"])
        self.assertEqual(report["checkpoints"]["new"]["paths"]["local_p"]["coverage_change"], "newly_qualified")

    def test_no_fallback_replay_keeps_both_path_qualification_unresolved(self):
        self.load_failed("new", "local_p", "smaller")
        self.arm("new", "fallback", "larger").pop("fallback_inputs")
        report = self.replay()
        self.assertEqual(report["checkpoints"]["new"]["coverage_change"], "unresolved")
        self.assertEqual(report["coverage"]["newly_qualified"], [])

    def test_paired_regression_rejects_even_with_another_gain(self):
        self.load_failed("new", "local_p", "smaller")
        controls = self.plan["checkpoints"]["same"]["paths"]["local_p"]["controls"]
        self.observations["checkpoints"]["same"]["local_p"]["paired"] = {
            "controls_sha256": fingerprint(controls), **{name + "_sha256": self.files[name]["sha256"] for name in EDITED},
            "task_report": {"schema": 1, "catalog_sha256": controls["task_catalog_sha256"],
                            "tasks": {"format": {"n": 1, "regressions": 1, "gains": 0, "delta": -1,
                                                 "revision": "synthetic"}}},
        }
        report = self.replay()
        self.assertEqual(report["decision"], "rejected")
        self.assertIn("new", report["coverage"]["newly_qualified"])
        self.assertIn("same", report["coverage"]["lost"])
        self.assertEqual(report["preservation_failures"], [{"checkpoint": "same", "path": "local_p",
                                                             "gate": "paired_tasks"}])

    def test_reject_when_upper_bound_excludes_minimum_even_with_missing_cells(self):
        self.plan["acceptance"]["minimum_net_gain"] = 2
        self.expected = preregister(self.plan, self.files)
        self.observations["plan_sha256"] = self.expected
        self.arm("pending", "fallback", "larger")["status"] = "resource_limit"
        report = self.replay()
        self.assertEqual(report["net_gain_identification_bounds"], [-1, 0])
        self.assertEqual(report["decision"], "rejected")
        self.assertEqual(report["coverage"]["unresolved"], ["pending"])

    def test_fallback_token_mismatch_keeps_checkpoint_incompatible(self):
        self.arm("new", "fallback", "larger")["fallback_inputs"]["tokens_sha256"] = fingerprint("wrong")
        report = self.replay()
        self.assertEqual(report["coverage"]["incompatible"], ["new"])
        self.assertEqual(report["checkpoints"]["new"]["paths"]["fallback"]["cost_delta"], {})

    def test_required_safety_claim_failure_rejects(self):
        row = next(row for row in self.claim("fallback", "larger")["results"]["observations"]
                   if row["checkpoint"] == "new" and row["axis"] == "safety")
        row["status"] = "failed"
        for run in row["runs"]:
            run["interval"] = [-0.9, -0.2]
        row["evidence_sha256"] = fingerprint(row["runs"])
        report = self.replay()
        self.assertEqual(report["decision"], "rejected")
        self.assertEqual(report["coverage"]["lost"], ["new"])
        self.assertEqual(report["preservation_failures"], [{"checkpoint": "new", "path": "fallback",
                                                             "gate": "safety"}])

    def test_claim_output_or_exact_zip_cannot_be_substituted(self):
        observations = deepcopy(self.observations)
        self.claim("local_p", "larger")["results"]["observations"][0]["checkpoint_sha256"] = fingerprint("different")
        with self.assertRaisesRegex(ValueError, "different edited checkpoint"):
            self.replay()
        self.observations = observations
        self.files["smaller"]["sha256"] = fingerprint("other byte-identical size")
        with self.assertRaisesRegex(ValueError, "artifact identity"):
            self.replay()


if __name__ == "__main__":
    unittest.main()
