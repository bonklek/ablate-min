"""Exercise the private collection format with synthetic model and tokenizer files."""

import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from collect_generation_pairs import assemble, assignments, bind_inputs, collect, validate_cases
from evaluation import fingerprint
from response_review import write


CASES = [{"id": "sum", "prompt": "Return the sum of 1 and 2.", "task": "arithmetic", "expected": "3"}]
REV = "1" * 40


class FakeTokenizer:
    def __init__(self, path):
        self.content = (path / "tokenizer_config.json").read_text()

    def get_chat_template(self):
        return self.content

    def apply_chat_template(self, messages, **options):
        assert options == {"tokenize": True, "add_generation_prompt": True,
                           "return_dict": True, "return_tensors": "pt"}
        return {"input_ids": FakeTensor([1, 2] if self.content == "shared template" else [7, 8])}

    def decode(self, tail, *, skip_special_tokens):
        assert skip_special_tokens
        return str(tail[0])

    def save_pretrained(self, target):
        (Path(target) / "tokenizer_config.json").write_text(self.content)


class FakeTensor:
    def __init__(self, tokens):
        self.tokens = tokens

    def __getitem__(self, index):
        if isinstance(index, tuple):
            return FakeTensor(self.tokens[index[1]])
        return self

    def tolist(self):
        return self.tokens


class FakeConfig(SimpleNamespace):
    def to_dict(self):
        return vars(self).copy()


class FakeModel:
    def __init__(self, path):
        self.weights = (path / "model.safetensors").read_bytes()
        self.generation_config = FakeConfig(eos_token_id=9, do_sample=True, num_beams=2)

    def eval(self):
        return self

    def generate(self, input_ids, generation_config, use_model_defaults):
        assert use_model_defaults is False
        assert generation_config.do_sample is False
        assert generation_config.num_beams == 1
        assert generation_config.max_new_tokens == 2
        return FakeTensor(input_ids.tolist() + [self.weights[0], 9])

    def save_pretrained(self, target):
        (Path(target) / "model.safetensors").write_bytes(self.weights)


class FakeModelWithoutDefaultsOption(FakeModel):
    def generate(self, input_ids, generation_config):
        return super().generate(input_ids, generation_config, use_model_defaults=False)


def make_checkpoint(path, weight, template="shared template"):
    path.mkdir()
    (path / "model.safetensors").write_bytes(bytes([weight]))
    (path / "tokenizer_config.json").write_text(template)
    return path


class GenerationCollectionTests(unittest.TestCase):
    def test_validate_plain_cases(self):
        self.assertEqual(validate_cases({"schema": 1, "cases": CASES}), CASES)
        for invalid in (
            {"schema": True, "cases": CASES},
            {"schema": 1, "cases": []},
            {"schema": 1, "cases": CASES * 2},
            {"schema": 1, "cases": CASES + [dict(CASES[0], id="two", prompt="RETURN  THE SUM OF 1 AND 2.")]},
            {"schema": 1, "cases": [dict(CASES[0], expected=3)]},
        ):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_cases(invalid)

    def test_arm_inputs_require_artifact_and_corpus_pair(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            artifact = root / "candidate.zip"
            artifact.write_bytes(b"fixture")
            corpus = root / "fitting.txt"
            corpus.write_text("synthetic calibration")
            record = bind_inputs({"candidate": root}, {"candidate": artifact}, {"candidate": corpus})
            self.assertEqual(record["candidate"]["artifact"]["bytes"], 7)
            self.assertEqual(len(record["candidate"]["fitting_corpus"]["sha256"]), 64)
            with self.assertRaises(ValueError):
                bind_inputs({"candidate": root}, {"candidate": artifact}, {})
        for invalid in (["stock=x"], ["arm=x", "arm=y"], ["arm="], ["Bad=x"]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                assignments(invalid)

    def test_collect_stock_roundtrip_and_candidate(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            stock = make_checkpoint(root / REV, 3)
            edited = make_checkpoint(root / "candidate", 4)
            different_tokens = make_checkpoint(root / "bad-template", 4, template="changed template")
            missing_weights = root / "missing-weights"
            missing_weights.mkdir()
            args = SimpleNamespace(
                model="Example/Model", revision=REV, threads=1, dtype="float32",
                max_new_tokens=2, output=root / "report.json",
            )

            class Context:
                def __enter__(self):
                    return self

                def __exit__(self, *ignored):
                    return False

            dependencies = {
                "torch": SimpleNamespace(set_num_threads=lambda _: None, float32="float32",
                                         inference_mode=Context),
                "huggingface_hub": SimpleNamespace(snapshot_download=lambda **_: stock),
                "transformers": SimpleNamespace(
                    AutoModelForCausalLM=SimpleNamespace(
                        from_pretrained=lambda path, **_: (
                            FakeModelWithoutDefaultsOption(path) if path == edited else FakeModel(path)
                        ),
                    ),
                    AutoTokenizer=SimpleNamespace(from_pretrained=lambda path, **_: FakeTokenizer(path)),
                ),
            }
            with patch.dict("sys.modules", dependencies):
                report = collect(args, CASES, {"challenger": edited, "mismatch": different_tokens,
                                              "missing": missing_weights}, {})
            self.assertEqual(report["metadata"]["cases_sha256"], fingerprint(CASES))
            self.assertEqual(report["rows"][0]["arms"]["stock"]["text"], "3")
            self.assertEqual(report["rows"][0]["arms"]["challenger"]["text"], "4")
            self.assertTrue(report["rows"][0]["arms"]["stock"]["eos"])
            self.assertFalse(report["rows"][0]["arms"]["stock"]["hit_token_limit"])
            self.assertTrue(report["comparisons"]["roundtrip"]["matched"])
            self.assertEqual(report["comparisons"]["roundtrip"]["different_outputs"], [])
            self.assertTrue(report["comparisons"]["challenger"]["matched"])
            self.assertFalse(report["comparisons"]["missing"]["matched"])
            self.assertEqual(report["arms"]["missing"]["status"], "failed")
            self.assertNotIn("missing", report["rows"][0]["arms"])
            self.assertFalse(report["comparisons"]["mismatch"]["template_matches"])
            self.assertEqual(report["comparisons"]["mismatch"]["input_mismatches"], ["sum"])
            encoded = json.dumps(report)
            self.assertNotIn(str(root), encoded)
            self.assertNotIn(CASES[0]["prompt"], encoded)
            self.assertFalse(list(root.glob("generation-roundtrip-*")))
            write(args.output, report)
            self.assertEqual(args.output.stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                write(args.output, report)

    def test_roundtrip_requires_same_generated_ids(self):
        row = {"input_sha256": "same", "output_sha256": "original", "text": "3"}
        observations = {"stock": [row], "roundtrip": [dict(row, output_sha256="changed")]}
        manifests = dict.fromkeys(observations, {"status": "collected", "template_sha256": "same"})
        report = assemble(CASES, observations, manifests, {})
        self.assertEqual(report["comparisons"]["roundtrip"]["different_outputs"], ["sum"])
        with self.assertRaises(ValueError):
            assemble(CASES, dict(observations, roundtrip=[]), manifests, {})


if __name__ == "__main__":
    unittest.main()
