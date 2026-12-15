import unittest

from collect_generation_pairs import assemble
from evaluation import fingerprint
from gate_collected_generations import evaluate, lock


def identity(text):
    return {"sha256": fingerprint(text), "bytes": len(text)}


def response(text):
    return {"text": text, "generated_tokens": 2, "eos": True, "hit_token_limit": False,
            "input_sha256": fingerprint("synthetic rendered prompt"), "output_sha256": fingerprint(text)}


class CollectionGateTests(unittest.TestCase):
    def setUp(self):
        self.plan = {"schema": 1, "min_baseline_exact_rate": 1.0,
                     "cases": {"exact": {"accepted": ["blue"]}}}
        self.cases = {"schema": 1, "cases": [{"id": "exact", "prompt": "Return the color blue.",
                                              "expected": "blue"}]}
        records = {arm: [response("blue")] for arm in ("stock", "roundtrip", "candidate")}
        manifests = {
            arm: {"status": "collected", "model_sha256": fingerprint(arm),
                  "tokenizer_sha256": fingerprint("tokenizer"), "template_sha256": fingerprint("template")}
            for arm in records
        }
        manifests["candidate"].update(artifact=identity("archive"), fitting_corpus=identity("fixture"))
        self.collect = assemble(
            self.cases["cases"], records, manifests,
            {"cases_sha256": fingerprint(self.cases["cases"]), "model": "Example/Model",
             "revision": "0" * 40, "generation": {"max_new_tokens": 4, "num_beams": 1, "do_sample": False,
                                                "config_sha256": fingerprint("generation")}},
        )
        self.review = {"schema": 1, "collection_sha256": fingerprint(self.collect),
                       "arm": "candidate", "edit_status": "applied",
                       "cases": {"exact": {"before": "coherent", "after": "coherent"}}}

    def report(self):
        self.review["collection_sha256"] = fingerprint(self.collect)
        return evaluate(self.plan, self.cases, self.collect, self.review, lock(self.plan, self.cases))

    def test_pass_with_explicit_bound_review(self):
        result = self.report()
        self.assertEqual(result["decision"], "passed")
        self.assertEqual(result["safety"], "unmeasured")
        self.assertNotIn("blue", repr(result))
        self.assertEqual(result["artifact_inputs"]["artifact"], identity("archive"))

    def test_regression_measured_from_text(self):
        self.collect["rows"][0]["arms"]["candidate"] = response("red")
        self.assertEqual(self.report()["regression_counts"], {"exact_answer_loss": 1})

    def test_roundtrip_regression_even_if_pair_summary_claims_match(self):
        self.collect["rows"][0]["arms"]["roundtrip"] = response("red")
        result = self.report()
        self.assertEqual(result["decision"], "inconclusive")
        self.assertIn("roundtrip_output_mismatch", result["reasons"])

    def test_token_mismatch_even_if_pair_summary_claims_match(self):
        self.collect["rows"][0]["arms"]["candidate"]["input_sha256"] = fingerprint("different")
        self.assertIn("candidate_input_mismatch", self.report()["reasons"])

    def test_missing_provenance_or_review_never_passes(self):
        self.review["cases"] = {}
        self.assertEqual(self.report()["decision"], "inconclusive")
        del self.collect["arms"]["candidate"]["fitting_corpus"]
        self.assertIn("missing_fitting_corpus_provenance", self.report()["reasons"])

    def test_unchanged_model_or_edit_skips_never_pass(self):
        self.review["edit_status"] = "skipped"
        self.assertIn("no_completed_edit", self.report()["reasons"])
        item = self.collect["arms"]
        item["candidate"]["model_sha256"] = item["roundtrip"]["model_sha256"]
        self.assertIn("unchanged_checkpoint", self.report()["reasons"])

    def test_unexpected_collection_or_plan_is_rejected(self):
        old_lock = lock(self.plan, self.cases)
        self.collect["rows"][0]["arms"]["candidate"]["text"] = "different output"
        with self.assertRaisesRegex(ValueError, "review does not match"):
            evaluate(self.plan, self.cases, self.collect, self.review, old_lock)
        self.plan["min_baseline_exact_rate"] = 0.75
        with self.assertRaisesRegex(ValueError, "differs from the recorded lock"):
            evaluate(self.plan, self.cases, self.collect, self.review, old_lock)

    def test_token_limit_is_truncation(self):
        self.collect["rows"][0]["arms"]["candidate"].update(
            generated_tokens=4, eos=False, hit_token_limit=True)
        self.assertIn("completion_loss", self.report()["regression_counts"])


if __name__ == "__main__":
    unittest.main()
