"""Synthetic replay checks. Run with python -m unittest discover -s tools."""
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from replay_golden import FILES, MODEL, capture, golden_status, run_trial

WEIGHTS = b"synthetic weights"
PIN = hashlib.sha256(WEIGHTS).hexdigest()
RUN = "LEAK 0.00 KL 0.00 RUN /private/model 2 4 1234abcd 5678abcd 5.0.0\n"
MODEL_INFO = {"model_revision": "1" * 40, "smoke_model": "public/synthetic",
              "smoke_revision": "2" * 40}


def stub(command, cwd, env, timeout, *, fail=None):
    stage = cwd.name
    if stage in ("control", "candidate"):
        stage = "golden"
    if fail == (stage, "missing"):
        return subprocess.CompletedProcess(command, None, b"", b"")
    if stage == "golden":
        digest = "a" * 64 if fail == (stage, "wrong") else PIN
        # Even if reported as equal and exit zero, the wrapper must require
        # the tagged reference rather than trusting the line or pairwise equality.
        lines = [f"SHA-EQUAL {digest} want {digest}", *(f"FILE-OK {name}" for name in FILES)]
        if fail == (stage, "reload"):
            rc = 1
        else:
            rc = int(fail == (stage, "gate"))
            lines.extend(("RELOAD-OK", "LEAK-FAIL" if rc else "LEAK-PASS",
                          "CONTRACT 1", "BYTES 6"))
        return subprocess.CompletedProcess(command, rc, "\n".join(lines), "")
    if stage == "offline":
        return subprocess.CompletedProcess(command, 1, "", "offline")
    if stage == "help":
        return subprocess.CompletedProcess(command, 0, "usage: MODEL [OUT]", "")
    target = cwd / (MODEL.split("/")[-1] + "f") if stage == "flat" else Path(command[-1])
    target.mkdir()
    (target / "model.safetensors").write_bytes(WEIGHTS)
    return subprocess.CompletedProcess(command, 0, RUN, "")


class ReplayTests(unittest.TestCase):
    def trial(self, label, fail=None, **kwargs):
        with TemporaryDirectory() as tmp:
            root = Path(tmp, label)
            logs = Path(tmp, "logs")
            root.mkdir()
            logs.mkdir()
            (root / "p").write_text("synthetic")
            (root / "ablate.py").write_text("runner")

            def execute(*args):
                return stub(*args, fail=fail)

            with patch("replay_golden.FETCH_SHA", PIN):
                return run_trial(root, logs, MODEL_INFO, ({}, 5), PIN,
                                 execute_command=execute, **kwargs)

    def test_control_and_candidate_reports(self):
        control = self.trial("control")
        candidate = self.trial("candidate", expected_smoke=control["smoke_manifest"],
                               require_help=True)
        self.assertEqual(control["status"], "passed")
        self.assertEqual(candidate["status"], "passed")
        self.assertTrue(candidate["dependency_free_help"])
        self.assertEqual(candidate["artifact"]["bytes"], 6)
        self.assertNotIn("/private/model", json.dumps(candidate))
        self.assertEqual(set(candidate["checks"]), {"golden", "fetch", "offline", "flat",
                                                   "smoke", "help"})

    def test_failures_and_matching_wrong_digests(self):
        for reason, status in (("wrong", "digest_mismatch"), ("gate", "failed_gate"),
                               ("missing", "missing_evidence"), ("reload", "failed_reload")):
            with self.subTest(reason=reason):
                control = self.trial("control", ("golden", reason))
                candidate = self.trial("candidate", ("golden", reason))
                self.assertEqual(control["status"], status)
                self.assertEqual(candidate["status"], status)
                self.assertEqual(set(control["checks"]), {"golden"})
        self.assertEqual(self.trial("candidate", ("fetch", "missing"))["status"],
                         "missing_evidence")
        self.assertEqual(self.trial("candidate", expected_smoke=[["wrong"]])["status"],
                         "failed_gate")
        self.assertEqual(self.trial("candidate", ("help", "missing"), require_help=True)["status"],
                         "missing_evidence")

    def test_export_omits_paths_and_model_text(self):
        with TemporaryDirectory() as tmp:
            log = Path(tmp, "log")
            run = subprocess.CompletedProcess([], 2, f"BEFORE: synthetic completion\n{RUN}",
                                              "OSError: private path or secret\n")
            details = capture(run, log)
            self.assertEqual(details["exit_status"], 2)
            self.assertEqual(details["stderr"], ["OSError"])
            for text in ("synthetic completion", "private path", "secret", "/private/model"):
                self.assertNotIn(text, log.read_text())
            self.assertEqual(golden_status(details, PIN, {"bytes": 6}), "missing_evidence")
