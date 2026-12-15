"""Tiny synthetic diagnostics and checkpoint files."""
from copy import deepcopy
import json
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from compare_diagnostics import check_diagnostics, compare_checkpoints, file_id, read_json

LAB = Path(__file__).resolve().parent


def safetensors(path, tensors, metadata=None):
    header = {}
    payload = bytearray()
    for name, value in tensors:
        offset = len(payload)
        payload.extend(struct.pack("<f", value))
        header[name] = {"dtype": "F32", "shape": [1], "data_offsets": [offset, len(payload)]}
    if metadata:
        header["__metadata__"] = metadata
    encoded = json.dumps(header).encode()
    path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + payload)


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.v9 = {
            "rows": [{"L": 1, "k": 1, "dro": 0.1, "kl": 0.05},
                     {"L": 1, "k": 2, "dro": 0.3, "kl": 0.08}],
            "baked": [{"block": 0, "k": 2, "alpha": 0.3}],
        }

    def test_archived_refs_validate(self):
        for arm in ("v7", "v8", "v9"):
            with self.subTest(arm=arm):
                reference = read_json(LAB / "refs" / f"{arm}_diag.json")
                result = check_diagnostics(reference, reference, arm)
                self.assertEqual(result["status"], "pass")

    def test_reject_incomplete_duplicate_and_nonfinite_rows(self):
        for changes, field in (
            (lambda d: d["rows"].pop(), "observed sweep row (1, 2): missing"),
            (lambda d: d["rows"].append(d["rows"][0]), "observed.rows[2]: duplicate"),
            (lambda d: d["rows"][0].update(dro=float("nan")), "observed.rows[0].dro"),
            (lambda d: d["rows"][0].pop("kl"), "observed.rows[0].kl"),
            (lambda d: d["baked"].clear(), "observed.baked: expected 1"),
            (lambda d: d["baked"][0].update(k=1), "observed.baked[0].k"),
            (lambda d: d["baked"][0].update(alpha=0.302), "observed baked row (0, 2).alpha"),
        ):
            observed = deepcopy(self.v9)
            changes(observed)
            result = check_diagnostics(self.v9, observed, "v9")
            self.assertEqual(result["status"], "fail")
            self.assertIn(field, result["errors"][0])
        observed = deepcopy(self.v9)
        observed["rows"].reverse()
        self.assertEqual(check_diagnostics(self.v9, observed, "v9")["status"], "pass")

    def test_extra_round_and_distinct_v8_winner(self):
        v8 = {"rounds": [[{"L": 1, "src": "con", "dro": 0.1, "kl": 0.01}]],
              "baked": [], "winner": "con"}
        observed = deepcopy(v8)
        observed["rounds"].append(observed["rounds"][0])
        self.assertEqual(check_diagnostics(v8, observed, "v8")["errors"],
                         ["observed.rounds: expected one sweep, found 2"])
        observed = deepcopy(v8)
        observed["winner"] = "beh"
        self.assertEqual(check_diagnostics(v8, observed, "v8")["errors"],
                         ["observed.winner: estimator differs"])


class CheckpointTests(unittest.TestCase):
    def test_same_diagnostics_distinct_storage_and_parameter_verdicts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            left, right = root / "left.safetensors", root / "right.safetensors"
            safetensors(left, [("a", 0.5), ("b", -0.5)])
            safetensors(right, [("b", -0.5), ("a", 0.5)], {"fixture": "different"})
            parameters, files = compare_checkpoints(left, right)
            self.assertEqual(parameters["status"], "pass")
            self.assertEqual(files["status"], "fail")
            self.assertEqual(files["left"], [file_id(left)])
            diagnostics = LAB / "refs" / "v9_diag.json"
            result = subprocess.run([sys.executable, str(LAB / "compare_diagnostics.py"), "v9",
                                     str(diagnostics), str(diagnostics),
                                     "--checkpoints", str(left), str(right)],
                                    capture_output=True, text=True)
            evidence = json.loads(result.stdout)
            self.assertEqual(result.returncode, 1)
            self.assertEqual(evidence["diagnostic_parity"]["status"], "pass")
            self.assertEqual(evidence["parameter_equality"]["status"], "pass")
            self.assertEqual(evidence["file_identity"]["status"], "fail")
            self.assertNotIn(tmp, result.stdout)
            safetensors(right, [("b", 0), ("a", 0.5)])
            parameters, files = compare_checkpoints(left, right)
            self.assertEqual(parameters["status"], "fail")
            self.assertEqual(files["status"], "fail")

    def test_single_and_sharded_and_invalid_index(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = root / "single.safetensors"
            safetensors(left, [("a", 0.5), ("b", -0.5)])
            safetensors(root / "first.safetensors", [("b", -0.5)])
            safetensors(root / "second.safetensors", [("a", 0.5)])
            index = root / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {
                "a": "second.safetensors", "b": "first.safetensors"}}))
            parameters, files = compare_checkpoints(left, root)
            self.assertEqual(parameters["status"], "pass")
            self.assertEqual(files["status"], "fail")
            self.assertEqual(len(files["right"]), 2)
            index.write_text(json.dumps({"weight_map": {
                "a": "first.safetensors", "b": "second.safetensors"}}))
            parameters, files = compare_checkpoints(left, root)
            self.assertEqual(parameters["status"], "unmeasured")
            self.assertIsNone(files)

    def test_reports_remain_unmeasured_without_files(self):
        diagnostics = LAB / "refs" / "v7_diag.json"
        result = subprocess.run([sys.executable, str(LAB / "compare_diagnostics.py"), "v7",
                                 str(diagnostics), str(diagnostics)], capture_output=True, text=True)
        evidence = json.loads(result.stdout)
        self.assertEqual(result.returncode, 0)
        self.assertEqual(evidence["diagnostic_parity"]["status"], "pass")
        self.assertEqual(evidence["parameter_equality"]["status"], "unmeasured")
        self.assertEqual(evidence["file_identity"]["status"], "unmeasured")
