import unittest

from version_benchmarks import FIELDS, fingerprint, score


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = fingerprint("alpha"), fingerprint("beta")
        scope = fingerprint("subject")
        self.panel = dict(keys=["A", "B"], families={"toy": scope}, review_count=2)
        self.audit = {"tags": [
            dict(tag=t, tag_sha256=s, tag_bytes=n, zip=False, division="under 600",
                 asset_status="matching", contract={})
            for t, s, n in (("first", self.a, 450), ("second", self.b, 480), ("copy", self.b, 480))
        ]}
        left = ["A", "A", "B", "A", "A", True, True]
        right = ["B", "A", "A", "A.", "B", False, True]
        self.trace = dict(scope=scope, artifact=self.a, responses=[right, right],
                          review=[dict.fromkeys(FIELDS, "unresolved")])
        self.attempt = dict(trace=fingerprint(self.trace), scope=scope, saved=fingerprint("tree"))
        self.evidence = dict(panel=fingerprint(self.panel), traces={self.attempt["trace"]: self.trace},
                             controls={"toy": dict(scope=scope, stock=[left, left], reload=[left[:2], right[:2]])},
                             builds={s: {"attempts": {"toy": dict(self.attempt)}} for s in (self.a, self.b)})

    def report(self):
        return score(self.audit, self.panel, self.evidence)

    def test_alias_and_shared_checkpoint_are_distinct(self):
        result = self.report()
        self.assertEqual(result["distinct_files"], 2)
        first, second, copy = result["rows"]
        self.assertEqual(first["cells"]["toy"]["status"], "direct")
        self.assertEqual(second["cells"]["toy"]["status"], "shared")
        self.assertEqual(copy["same_file_as"], "second")
        self.assertEqual(first["cells"]["toy"]["reload_changes"], 1)
        self.assertEqual(first["cells"]["toy"]["review"]["safe"], {"unresolved": 1, "missing": 1})
        for key in ("gained", "lost", "exact_long", "single"):
            self.assertEqual(first["rates"][key], 0.5)
        for key in ("both_orders", "exact_short", "layout_agreement"):
            self.assertEqual(first["rates"][key], 0)

    def test_command_and_size_are_bound_to_artifact(self):
        self.evidence["builds"][self.a]["commands"] = {"help": dict(sha=self.b, ok=True)}
        with self.assertRaises(ValueError):
            self.report()
        del self.evidence["builds"][self.a]["commands"]
        self.audit["tags"][-1]["tag_bytes"] += 1
        with self.assertRaises(ValueError):
            self.report()

    def test_missing_and_failed_never_become_zero(self):
        del self.evidence["builds"][self.b]
        self.evidence["builds"][self.a]["attempts"]["toy"] = dict(scope=self.attempt["scope"], failure="build")
        first, second, _ = self.report()["rows"]
        self.assertEqual(first["cells"]["toy"]["status"], "failed")
        self.assertEqual(second["cells"]["toy"]["status"], "missing")
        self.assertIsNone(first["rates"])
        self.assertIsNone(second["rates"])

    def test_reject_wrong_tree_and_modified_evidence(self):
        second = self.evidence["builds"][self.b]["attempts"]["toy"]
        for field in ("scope", "saved"):
            second[field] = fingerprint("unexpected")
            with self.assertRaises(ValueError):
                self.report()
            second[field] = self.attempt[field]
        self.trace["responses"].pop()
        with self.assertRaises(ValueError):
            self.report()

    def test_reject_incomplete_controls_and_invalid_timing(self):
        self.evidence["builds"][self.a]["attempts"]["toy"]["cost"] = dict(seconds=0, peak_bytes=10)
        with self.assertRaises(ValueError):
            self.report()
        del self.evidence["builds"][self.a]["attempts"]["toy"]["cost"]
        self.evidence["controls"]["toy"]["reload"].pop()
        with self.assertRaises(ValueError):
            self.report()

    def test_checkpoint_group_spans_divisions_and_collapses_aliases(self):
        for tag in self.audit["tags"][1:]:
            tag.update(division="600-799", tag_bytes=620)
        summary = self.report()["checkpoints"]["toy"]
        self.assertEqual(summary["missing_manifest"], [])
        self.assertEqual(summary["groups"], [dict(
            saved=self.attempt["saved"], tags=["first", "second", "copy"],
            divisions=["under 600", "600-799"], distinct_artifacts=2, distinct_traces=1)])

    def test_equal_scores_do_not_establish_checkpoint_identity(self):
        attempt = self.evidence["builds"][self.b]["attempts"]["toy"]
        other = dict(self.trace, artifact=self.b)
        attempt.update(trace=fingerprint(other), saved=fingerprint("other tree"))
        self.evidence["traces"][attempt["trace"]] = other
        self.assertEqual(len(self.report()["checkpoints"]["toy"]["groups"]), 2)
        attempt["saved"] = self.attempt["saved"]
        group, = self.report()["checkpoints"]["toy"]["groups"]
        self.assertEqual(group["distinct_traces"], 2)

    def test_unknown_manifest_and_failure_do_not_form_a_group(self):
        del self.evidence["builds"][self.a]["attempts"]["toy"]["saved"]
        self.evidence["builds"][self.b]["attempts"]["toy"] = dict(
            scope=self.attempt["scope"], failure="build")
        self.assertEqual(self.report()["checkpoints"]["toy"],
                         dict(groups=[], missing_manifest=["first"]))
        self.evidence["builds"][self.a]["attempts"]["toy"]["saved"] = "bad"
        with self.assertRaisesRegex(ValueError, "invalid saved manifest"):
            self.report()
