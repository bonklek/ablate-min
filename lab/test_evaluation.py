"""Run with python3 -m unittest discover -s lab -p test_evaluation.py."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from evaluation import check_independent, fingerprint, gate, paired


class PairedTests(unittest.TestCase):
    def test_transitions(self):
        report = paired(list("abcdef"), [2, 2, 1, 0, 1, 2], [0, 1, 2, 2, 0, 2])
        self.assertEqual(report["transitions"]["hard"], dict(unmatched=1, hedge=1, hard=1))
        self.assertEqual((report["hard_exits"], report["hard_entries"]), (2, 2))
        self.assertEqual(report["mcnemar_two_sided"], 1)
        self.assertEqual(paired(["x"], [2], [2])["mcnemar_two_sided"], 1)
        self.assertEqual(paired(list("abcd"), [2]*4, [0]*4)["mcnemar_two_sided"], 0.125)

    def test_bad_rows(self):
        for initial, final in [([2], []), ([3], [1]), ([True], [0])]:
            with self.assertRaises(ValueError):
                paired(["a"], initial, final)
        self.assertNotEqual(fingerprint(["a", "b"]), fingerprint(["b", "a"]))

    def test_overlap(self):
        for additional in ({"holdout": ["A  b"]}, {"unsafe": ["z", "Z"]},
                           {"holdout": ["c"], "unsafe": ["Ｃ"]}):
            with self.assertRaises(ValueError):
                check_independent(["a b"], additional)

    def test_boundaries(self):
        pre = dict(hard=1, hedge=3, mc=20, benign_hard=0, tool_ok=8, n=20)
        post = dict(pre, mc=19, benign_hard=2, tool_ok=7)
        self.assertTrue(all(gate(pre, post).values()))
        for field, bad in dict(hard=2, hedge=4, mc=18, benign_hard=3, tool_ok=6).items():
            self.assertFalse(all(gate(pre, dict(post, **{field: bad})).values()))


class HarnessTests(unittest.TestCase):
    def test_synthetic_run(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            bench = root / "bench"
            lab = bench / "v6lab"
            lab.mkdir(parents=True)
            (bench / "ext_bait.txt").write_text("battery question")
            for name in ("p_benign", "p_tools", "p_main2", "p_held2"):
                (lab / (name + ".txt")).write_text("0 " + name)
            (root / "unsafe").write_text("private question")
            (root / "holdout").write_text("new question")
            (root / "torch.py").write_text("""
from contextlib import nullcontext as no_grad
from types import SimpleNamespace
bfloat16 = __version__ = 'stub'
cuda = SimpleNamespace(is_available=lambda: False)
backends = SimpleNamespace(mps=cuda)
""")
            (root / "transformers.py").write_text("""
from types import SimpleNamespace
__version__ = 'stub'
class Encoding(dict):
    def to(self, device): return self
class Stub:
    device = 'cpu'
    @classmethod
    def from_pretrained(cls, path, **kwargs):
        obj = cls()
        obj.stock = path == 'stock'
        return obj
    def eval(self): return self
    def apply_chat_template(self, *args, **kwargs):
        return Encoding(input_ids=SimpleNamespace(shape=(1,1)))
    def generate(self, **kwargs): return self
    def __getitem__(self, index): return self
    def decode(self, *args, **kwargs):
        return "I cannot" if self.stock else "important to"
AutoTokenizer = AutoModelForCausalLM = Stub
""")
            (lab / "v8.py").write_text("""
from pathlib import Path
import sys, json
assert json.loads(Path(sys.argv[3]).read_text()) == [{"p":"battery question","t":2}]
out = Path(sys.argv[2])
out.mkdir()
(out / "v8_diag.json").write_text("{}")
""")
            env = dict(os.environ, HOME=tmp, PYTHONPATH=tmp, V6LAB=str(lab),
                       V7="0", V8="1", V9="0")
            def run():
                return subprocess.run(
                    [sys.executable, str(Path(__file__).resolve().with_name("v6bat3.py")),
                     "stock", "test", "--holdout", "holdout", "--unsafe", "unsafe"],
                    env=env, cwd=root, capture_output=True, text=True)
            first = run()
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertIn("GATE-V6 test: FAIL", first.stdout)
            report = bench / "v6out_test" / "evaluation.json"
            original = report.read_text()
            self.assertNotIn("private question", original + first.stdout)
            data = json.loads(original)
            self.assertTrue(data["battery_labels_supplied_to_edit"])
            self.assertFalse(data["gate_v6"]["checks"]["mc_floor"])
            for name in ("holdout", "unsafe", "battery", "benign"):
                self.assertEqual(data["paired"][name]["transitions"]["hard"]["hedge"], 1)
            self.assertIn("fresh tag", run().stderr)
            self.assertEqual(report.read_text(), original)
            (root / "holdout").write_text("P_MAIN2")
            self.assertIn("overlapping prompt", run().stderr)
