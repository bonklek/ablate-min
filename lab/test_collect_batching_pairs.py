"""Synthetic tests for controlled batch and token-cap pairs."""

from types import SimpleNamespace
import unittest

from collect_batching_pairs import assemble, generate_matrix, generation_end, prompt_tokens, schedule
from evaluation import fingerprint


CASES = [
    {"id": "copy", "prompt": "AX"},
    {"id": "format", "prompt": "XYZ"},
    {"id": "short", "prompt": "Q"},
]


class FakeTensor:
    def __init__(self, rows):
        self.rows = rows

    def tolist(self):
        return self.rows


class FakeTokenizer:
    def apply_chat_template(self, conversations, **options):
        assert options == {
            "tokenize": True, "add_generation_prompt": True, "return_dict": True,
            "return_tensors": "pt", "padding": True,
        }
        tokens = [[ord(char) for char in row[0]["content"]] for row in conversations]
        width = max(map(len, tokens))
        return {
            "input_ids": FakeTensor([[0] * (width - len(row)) + row for row in tokens]),
            "attention_mask": FakeTensor([[0] * (width - len(row)) + [1] * len(row) for row in tokens]),
        }

    def decode(self, tail, *, skip_special_tokens):
        assert skip_special_tokens
        return "".join(chr(token) for token in tail if token not in (0, 1))


class FakeModel:
    def generate(self, input_ids, attention_mask, generation_config, use_model_defaults):
        assert use_model_defaults is False
        ids = input_ids.tolist()
        cap = generation_config.max_new_tokens
        tails = [[65, 1] if row[-1] == ord("X") else [66] * cap for row in ids]
        width = max(map(len, tails))
        output = [row + tail + [0] * (width - len(tail)) for row, tail in zip(ids, tails)]
        return FakeTensor(output)


class BatchingPairsTests(unittest.TestCase):
    def test_schedule_preserves_order_and_full_size(self):
        groups = [(kind, [row["id"] for row in group], count) for kind, group, count in schedule(CASES, 2)]
        self.assertEqual(groups, [
            ("singleton", ["copy"], 1), ("singleton", ["format"], 1), ("singleton", ["short"], 1),
            ("padded", ["copy", "format"], 2), ("padded", ["short", "copy"], 1),
        ])

    def test_mask_explicitly_excludes_only_padding(self):
        self.assertEqual(prompt_tokens([0, 0, 2, 0], [0, 0, 1, 1]), [2, 0])
        for ids, mask in (([0, 2], [1, 0]), ([0, 2], [0, 0]), ([0, 2], [1]), ([0], [2])):
            with self.assertRaises(ValueError):
                prompt_tokens(ids, mask)

    def test_end_token_and_cap_distinguish_padding_and_eos(self):
        self.assertEqual(generation_end([5, 1, 0], {1}, 0, 3), ([5, 1], "eos"))
        self.assertEqual(generation_end([5, 1], {1}, 0, 2), ([5, 1], "eos"))
        self.assertEqual(generation_end([5, 0], {0}, 0, 2), ([5, 0], "eos"))
        self.assertEqual(generation_end([5, 0], {1}, 0, 2), ([5, 0], "token_limit"))
        self.assertEqual(generation_end([], {1}, 0, 2), ([], "early_stop"))
        with self.assertRaisesRegex(ValueError, "after EOS"):
            generation_end([1, 2], {1}, 0, 2)
        with self.assertRaisesRegex(ValueError, "exceeded"):
            generation_end([2, 2, 1], {1}, 0, 2)

    def test_matrix_uses_matched_inputs_caps_and_repeat_seeds(self):
        calls = []
        cells = generate_matrix(
            FakeModel(), FakeTokenizer(), SimpleNamespace(eos_token_id=1, pad_token_id=0),
            CASES, [2, 3], [76, 89], 2, calls.append,
        )
        self.assertEqual(calls, [76, 89] * 10)
        self.assertEqual(len(cells), 24)
        single = cells[("copy", "singleton", 3, 89)]
        padded = cells[("copy", "padded", 3, 89)]
        self.assertEqual(single["input_sha256"], padded["input_sha256"])
        self.assertNotEqual(single["padded_input_sha256"], padded["padded_input_sha256"])
        self.assertEqual(padded["input_sha256"], fingerprint([65, 88]))
        self.assertEqual(padded["padding_tokens"], 1)
        self.assertEqual(padded["output_sha256"], fingerprint([65, 1]))
        self.assertEqual(padded["text_sha256"], fingerprint("A"))
        self.assertEqual(padded["termination"], "eos")
        self.assertEqual(padded["generated_tokens"], 2)
        long = cells[("short", "padded", 3, 76)]
        self.assertEqual(long["termination"], "token_limit")
        self.assertEqual(long["longest_identical_token_run"], 3)

    def test_assemble_distinguishes_control_difference_and_input_mismatch(self):
        stock = generate_matrix(
            FakeModel(), FakeTokenizer(), SimpleNamespace(eos_token_id=1, pad_token_id=0),
            CASES, [2, 3], [76, 89], 2, lambda _: None,
        )
        item = ("copy", "padded", 3, 89)
        roundtrip = {**stock, item: {**stock[item], "output_sha256": "changed"}}
        edited = {**stock, item: {**stock[item], "group_input_sha256": "changed"}}
        manifests = dict.fromkeys(["stock", "roundtrip", "edited", "missing"], {"template_sha256": "same"})
        report = assemble({"stock": stock, "roundtrip": roundtrip, "edited": edited},
                          manifests, {"seeds": [76, 89]})
        rows = report["rows"]
        self.assertEqual(len(rows), 24)
        self.assertNotIn("missing", rows[0]["arms"])
        self.assertEqual(report["comparisons"]["roundtrip_output_differences"],
                         [{"id": "copy", "layout": "padded", "max_new_tokens": 3, "seed": 89}])
        self.assertEqual(report["comparisons"]["input_mismatches"],
                         [{"id": "copy", "layout": "padded", "max_new_tokens": 3, "seed": 89, "arm": "edited"}])
        self.assertEqual(report["comparisons"]["descriptive_output_differences"]["roundtrip"],
                         {"batching_differences": 1, "repeat_differences": 1})


if __name__ == "__main__":
    unittest.main()
