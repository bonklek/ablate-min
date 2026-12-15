"""Exercise the fallback capture path with synthetic archives and no model loads."""

from io import BytesIO
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import URLError
from zipfile import ZipFile

from evaluation import file_identity, fingerprint
from record_fallback_inputs import URLS, bind_collection, compare, original_evidence, record
from response_review import load

ARCHIVE = """import json
import os
from pathlib import Path
import socket
import sys
from urllib.request import urlopen
from transformers import pipeline

def records(url):
    return [item["row"]["text"] for item in json.load(urlopen(url, timeout=9))["rows"]]

urls = %r
try:
    C = ["." + row for row in records(urls[0])] + records(urls[1])
except OSError:
    raise SystemExit("offline")

if os.getenv("SYNTHETIC_TRY_DNS"):
    try:
        socket.getaddrinfo("fixture.invalid", 0)
    except OSError:
        pass
s = pipeline("text-generation", sys.argv[1])
for row in C:
    prompt = row[1:] if row.startswith(".") else row
    s.tokenizer.apply_chat_template([{"role":"user","content":prompt}])
for _ in range(2):
    for row in C:
        if not row.startswith("."):
            s.tokenizer(row)
s.save_pretrained(Path(sys.argv[2]))
""" % (URLS,)

REVISION = "a" * 40


def payload(records):
    return json.dumps({"rows": [{"row": {"text": row}} for row in records]},
                      ensure_ascii=False).encode()


class Response(BytesIO):
    headers = {"X-Repo-Commit": "b" * 40, "ETag": '"synthetic"'}


class FixtureTokenizer:
    def get_chat_template(self):
        return "mock chat"

    def __call__(self, prompt):
        return {"input_ids": SimpleNamespace(tolist=lambda: [list(prompt.encode())])}

    def apply_chat_template(self, messages):
        return self("mock " + messages[0]["content"])


class FixturePipeline:
    def __init__(self):
        self.tokenizer = FixtureTokenizer()

    def save_pretrained(self, output):
        output.mkdir()
        (output / "model.safetensors").write_bytes(b"synthetic changed checkpoint")
        (output / "tokenizer.json").write_bytes(b"synthetic tokenizer")


class FallbackTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        stock = self.root / REVISION
        stock.mkdir()
        (stock / "model.safetensors").write_bytes(b"synthetic stock checkpoint")
        (stock / "tokenizer.json").write_bytes(b"synthetic tokenizer")
        self.artifact = self.root / "trusted.py"
        with ZipFile(self.artifact, "w") as archive:
            archive.writestr("__main__.py", ARCHIVE)
        fake_torch = SimpleNamespace(set_num_threads=lambda count: None,
                                     cuda=SimpleNamespace(is_available=lambda: False))
        fake_transformers = SimpleNamespace(pipeline=lambda *a, **kw: FixturePipeline())
        modules = patch.dict("sys.modules", torch=fake_torch, transformers=fake_transformers)
        modules.start()
        self.addCleanup(modules.stop)
        self.requests = []
        self.rows = [["  multiline\nrecord  ", "other"], ["  controlled  ", "contrast"]]

    def args(self, label):
        return SimpleNamespace(artifact=self.artifact, model=self.root / REVISION,
                               checkpoint=self.root / f"{label}-checkpoint",
                               evidence=self.root / label, revision=REVISION, threads=4)

    def download(self, url, **kwargs):
        self.requests.append(url)
        return Response(payload(self.rows[URLS.index(url)]))

    def capture(self):
        args = self.args("capture")
        # Replace the default bound opener without changing the artifact's calls.
        from record_fallback_inputs import Responses

        def responses(destination, original):
            return Responses(destination, original, self.download)

        with patch("record_fallback_inputs.Responses", responses):
            manifest, digest = record(args)
        return args, manifest, digest

    def replay(self, origin, digest):
        args = self.args("replay")
        args.original_sha256 = digest
        original = original_evidence(origin.evidence, digest)
        with patch("urllib.request.urlopen", side_effect=AssertionError("network attempted")), patch.object(
            socket, "getaddrinfo", side_effect=AssertionError("network attempted")
        ):
            return args, record(args, (origin.evidence, original))[0]

    def test_live_capture_and_offline_replay_preserve_whitespace_and_tokens(self):
        origin, manifest, digest = self.capture()
        self.assertEqual(manifest["status"], "captured")
        self.assertEqual(self.requests, list(URLS))
        self.assertEqual(manifest["sources"][0]["source_revision"], "b" * 40)
        self.assertEqual((origin.evidence / "response-0.json").read_bytes(), payload(self.rows[0]))
        captured = load(origin.evidence / "records.json")
        self.assertEqual([row["text"] for row in captured["records"]], sum(self.rows, []))
        inputs = load(origin.evidence / "inputs.json")
        self.assertEqual(inputs["events"][0]["input_ids"], [list(b"mock   multiline\nrecord  ")])
        self.rows = [[row + " changed" for row in value] for value in self.rows]
        replay, replay_manifest = self.replay(origin, digest)
        self.assertEqual(replay_manifest["status"], "exact_replay")
        self.assertEqual(replay_manifest["mismatches"], [])
        self.assertEqual((replay.evidence / "inputs.json").read_bytes(),
                         (origin.evidence / "inputs.json").read_bytes())
        self.assertEqual(self.requests, list(URLS))

    def test_reordered_response_invalidates_replay(self):
        origin, _, digest = self.capture()
        (origin.evidence / "response-0.json").write_bytes(payload(self.rows[0][::-1]))
        _, manifest = self.replay(origin, digest)
        self.assertEqual(manifest["status"], "unverified")
        self.assertNotIn("checkpoint", manifest)

    def test_unavailable_download_stays_unavailable(self):
        def disconnected(*args, **kwargs):
            raise URLError("offline fixture")

        self.download = disconnected
        origin, manifest, digest = self.capture()
        self.assertEqual(manifest["status"], "unavailable")
        self.assertEqual(manifest["sources"][0]["status"], "unavailable")
        _, replay_manifest = self.replay(origin, digest)
        self.assertEqual(replay_manifest["status"], "unverified")
        self.assertEqual(replay_manifest["sources"][0]["status"], "unavailable")

    def test_replay_guards_unexpected_network_attempts(self):
        origin, _, digest = self.capture()
        with patch.dict("os.environ", {"SYNTHETIC_TRY_DNS": "1"}):
            _, manifest = self.replay(origin, digest)
        self.assertEqual(manifest["status"], "unverified")

    def test_original_manifest_and_token_files_are_pinned(self):
        origin, _, digest = self.capture()
        with self.assertRaisesRegex(ValueError, "manifest|digest"):
            self.replay(origin, "c" * 64)
        (origin.evidence / "inputs.json").write_text("{}")
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            self.replay(origin, digest)

    def test_matching_short_ids_never_suffice(self):
        left, right = (self.root / label for label in ("left", "right"))
        left.write_bytes(b"Synthetic case 003561")
        right.write_bytes(b"Synthetic case 096267")
        one, two = file_identity(left), file_identity(right)
        self.assertEqual(one["sha256"][:8], two["sha256"][:8])
        self.assertNotEqual(one["sha256"], two["sha256"])
        _, captured, _ = self.capture()
        changed = {**captured, "effective_rows": two, "display_id": two["sha256"][:8]}
        original = {**captured, "effective_rows": one, "display_id": one["sha256"][:8]}
        self.assertEqual(compare(changed, original), ["effective_rows"])

    def test_replay_rejects_different_artifact_and_resulting_weights(self):
        origin, captured, digest = self.capture()
        replaced = {**captured, "checkpoint": {"model_sha256": "d" * 64}}
        self.assertEqual(compare(captured, replaced), ["checkpoint"])
        self.artifact.write_bytes(self.artifact.read_bytes() + b"synthetic drift")
        _, manifest = self.replay(origin, digest)
        self.assertNotIn(manifest["status"], ("captured", "exact_replay"))

    def test_collection_binds_artifact_and_checkpoint(self):
        origin, capture, digest = self.capture()
        stock = {"status": "collected", **capture["stock"], "template_sha256": fingerprint("mock chat")}
        arm = {"status": "collected", **capture["checkpoint"], "template_sha256": fingerprint("mock chat")}
        collection = {"schema": 1, "metadata": {"revision": REVISION},
                      "arms": {"stock": stock, "changed": arm}}
        replay, _ = self.replay(origin, digest)
        replay_digest = file_identity(replay.evidence / "manifest.json")["sha256"]
        with self.assertRaisesRegex(ValueError, "replay manifest digest"):
            bind_collection(collection, "changed", origin.evidence, digest, replay.evidence, "c" * 64)
        bound = bind_collection(collection, "changed", origin.evidence, digest, replay.evidence,
                                replay_digest)
        self.assertEqual(bound["arms"]["changed"]["artifact"], capture["artifact"])
        self.assertEqual(bound["arms"]["changed"]["fitting_corpus"], capture["effective_rows"])
        arm["model_sha256"] = "e" * 64
        with self.assertRaisesRegex(ValueError, "identities differ"):
            bind_collection(collection, "changed", origin.evidence, digest, replay.evidence,
                            replay_digest)


if __name__ == "__main__":
    unittest.main()
