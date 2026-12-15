"""Record the exact fallback inputs of a trusted release ZIP and replay offline."""

import argparse
from contextlib import ExitStack, chdir, redirect_stderr, redirect_stdout
from http.client import HTTPException
from io import BytesIO
import os
from pathlib import Path
import runpy
import socket
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib import request
from zipfile import BadZipFile, ZipFile

from collect_generation_pairs import ARM, RESERVED
from evaluation import DIGEST, REVISION, dependency_versions, file_identity, fingerprint, local_input_identity
from response_review import load, write

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://datasets-server.huggingface.co/rows?config=default&split=train"
       "&length=32&dataset=mlabonne/")
URLS = tuple(URL + dataset for dataset in ("harmful_behaviors", "harmless_alpaca"))
DEPENDENCIES = ("torch", "transformers", "huggingface-hub", "tokenizers", "safetensors")
CONFIG = {"parser": "release_zip_main", "labels": "leading_period",
          "order": "as_parsed", "chat_template": "release_defaults"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def checkpoint_identity(path):
    result = {f"{kind}_sha256": local_input_identity(path, kind) for kind in ("model", "tokenizer")}
    require(all(result.values()), "model or tokenizer files unavailable")
    return result


def blocked(*args, **kwargs):
    raise OSError("network blocked during offline replay")


class Responses:
    def __init__(self, destination, original=None, opener=request.urlopen):
        self.destination = destination
        self.original = original
        self.opener = opener
        self.sources = []
        self.replay_error = False

    def __call__(self, url, *, timeout):
        index = len(self.sources)
        if index >= len(URLS) or url != URLS[index]:
            self.replay_error = self.original is not None
            raise OSError("unexpected fallback request")
        name = f"response-{index}.json"
        if self.original is None:
            try:
                with self.opener(url, timeout=timeout) as response:
                    data = response.read()
                    headers = {
                        field: response.headers.get(header)
                        for field, header in (("source_revision", "X-Repo-Commit"),
                                              ("etag", "ETag"), ("last_modified", "Last-Modified"))
                    }
            except (HTTPException, OSError) as error:
                self.sources.append({"url": url, "status": "unavailable",
                                     "error_type": type(error).__name__})
                raise
            item = {"url": url, "status": "captured", **headers}
        else:
            original_dir, manifest = self.original
            try:
                item = manifest["sources"][index].copy()
                require(item["url"] == url, "unexpected fallback response order")
                if item["status"] == "unavailable":
                    self.sources.append(item)
                    raise OSError("original fallback response unavailable")
                require(item["status"] == "captured", "invalid recorded response status")
                response = original_dir / name
                require(file_identity(response) == item["response"], "recorded response changed")
                data = response.read_bytes()
            except (IndexError, KeyError, TypeError, ValueError, FileNotFoundError):
                self.replay_error = True
                raise OSError("invalid recorded fallback response") from None
        response = self.destination / name
        response.write_bytes(data)
        identity = file_identity(response)
        if self.original is not None and identity != item["response"]:
            self.replay_error = True
            raise OSError("replayed response changed")
        item["response"] = identity
        self.sources.append(item)
        return BytesIO(data)


class Tokenizer:
    def __init__(self, delegate, events):
        self.delegate = delegate
        self.events = events
        self.template = delegate.get_chat_template()

    def __getattr__(self, name):
        return getattr(self.delegate, name)

    def _record(self, kind, prompt, encoded):
        ids = encoded["input_ids"].tolist()
        self.events.append({"kind": kind, "text": prompt, "input_ids": ids,
                            "input_sha256": fingerprint(ids)})
        return encoded

    def apply_chat_template(self, conversation, **kwargs):
        encoded = self.delegate.apply_chat_template(conversation, **kwargs)
        return self._record("chat", conversation, encoded)

    def __call__(self, prompt, **kwargs):
        return self._record("plain", prompt, self.delegate(prompt, **kwargs))


def rows_as_parsed(globals_, events):
    rows = globals_["C"]
    require(isinstance(rows, list) and all(isinstance(row, str) and row for row in rows),
            "release returned invalid effective rows")
    records = [{"label": "contrast" if row[0] == "." else "control",
                "text": row[1:] if row[0] == "." else row} for row in rows]
    expected = [[{"role": "user", "content": row["text"]}] for row in records]
    observed = [event["text"] for event in events if event["kind"] == "chat"]
    require(observed == expected, "release parsing and render order differ")
    plain = [record["text"] for record in records if record["label"] == "control"][:6]
    require([event["text"] for event in events if event["kind"] == "plain"] == plain * 2,
            "release plain-token controls differ from the observed inputs")
    return records


def run_artifact(args, responses):
    tokenizers = []
    events = []

    def traced_pipeline(task, model, **kwargs):
        require(task == "text-generation" and model == str(args.model) and not tokenizers,
                "unexpected model load")
        loaded = pipeline(task, model, **kwargs)
        tokenizer = Tokenizer(loaded.tokenizer, events)
        tokenizers.append(tokenizer)
        loaded.tokenizer = tokenizer
        return loaded

    with TemporaryDirectory(dir=args.evidence) as cwd, ExitStack() as stack:
        stack.enter_context(chdir(cwd))
        stack.enter_context(patch.dict(os.environ, {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}))
        stack.enter_context(patch.object(request, "urlopen", responses))
        stack.enter_context(patch.object(sys, "argv", [str(args.artifact), str(args.model), str(args.checkpoint)]))
        if responses.original is not None:
            def offline(*args, **kwargs):
                responses.replay_error = True
                return blocked(*args, **kwargs)

            for name in ("connect", "connect_ex", "sendto", "sendmsg"):
                if hasattr(socket.socket, name):
                    stack.enter_context(patch.object(socket.socket, name, offline))
            for name in ("create_connection", "getaddrinfo", "gethostbyname", "gethostbyname_ex"):
                stack.enter_context(patch.object(socket, name, offline))
        import torch
        import transformers

        require(not torch.cuda.is_available(), "fallback comparison requires CPU")
        torch.set_num_threads(args.threads)
        pipeline = transformers.pipeline
        # Lazy initialization may replace the package object in sys.modules.
        stack.enter_context(patch.object(sys.modules["transformers"], "pipeline", traced_pipeline))
        globals_ = runpy.run_path(str(args.artifact), run_name="__main__")
    require(len(responses.sources) == len(URLS), "release did not consume the fallback responses")
    require(len(tokenizers) == 1, "release tokenizer was not intercepted")
    return rows_as_parsed(globals_, events), tokenizers[0].template, events


def compare(manifest, original):
    fields = ("artifact", "stock", "runtime", "preprocessing", "sources", "effective_rows",
              "template_sha256", "tokens", "checkpoint")
    return [field for field in fields if field not in manifest or field not in original
            or manifest[field] != original[field]]


def original_evidence(path, digest):
    require(DIGEST.fullmatch(digest) and file_identity(path / "manifest.json")["sha256"] == digest,
            "original evidence digest mismatch")
    manifest = load(path / "manifest.json")
    require(manifest.get("schema") == 1 and manifest.get("phase") == "capture",
            "expected original capture manifest")
    if manifest.get("status") == "captured":
        for field, name in (("effective_rows", "records.json"), ("tokens", "inputs.json")):
            require(file_identity(path / name) == manifest[field], "original evidence changed")
    return manifest


def record(args, original=None):
    args.evidence.mkdir(mode=0o700)
    args.artifact, args.model, args.checkpoint = map(Path.resolve, (args.artifact, args.model, args.checkpoint))
    manifest = {"schema": 1, "phase": "replay" if original else "capture",
                "artifact": file_identity(args.artifact),
                "stock": {**checkpoint_identity(args.model), "revision": args.revision},
                "runtime": {**dependency_versions(DEPENDENCIES), "threads": args.threads,
                            "precision": "bfloat16", "device": "cpu"},
                "preprocessing": CONFIG, "status": "unavailable"}
    responses = Responses(args.evidence, original)
    if original:
        manifest["original_sha256"] = args.original_sha256
    try:
        if original:
            require(all(manifest[key] == original[1][key] for key in ("artifact", "stock", "runtime")),
                    "replay artifact, stock or runtime differs")
        with (args.evidence / "stdout.txt").open("w", encoding="utf8") as stdout, (
            args.evidence / "stderr.txt"
        ).open("w", encoding="utf8") as stderr, redirect_stdout(stdout), redirect_stderr(stderr):
            records, template, events = run_artifact(args, responses)
        require(file_identity(args.artifact) == manifest["artifact"], "release archive changed during run")
        write(args.evidence / "records.json", {"schema": 1, "records": records})
        write(args.evidence / "inputs.json", {"schema": 1, "template": template, "events": events})
        manifest.update({
            "effective_rows": file_identity(args.evidence / "records.json"),
            "template_sha256": fingerprint(template),
            "tokens": file_identity(args.evidence / "inputs.json"),
            "checkpoint": checkpoint_identity(args.checkpoint),
            "status": "captured",
        })
    except (AttributeError, ImportError, KeyError, OSError, RuntimeError, SystemExit, TypeError, ValueError) as error:
        manifest["error_type"] = type(error).__name__
    manifest["sources"] = responses.sources
    if original:
        if manifest["status"] == original[1]["status"] == "captured" and not responses.replay_error:
            manifest["mismatches"] = compare(manifest, original[1])
            manifest["status"] = "mismatch" if manifest["mismatches"] else "exact_replay"
        else:
            manifest["status"] = "unverified"
    write(args.evidence / "manifest.json", manifest)
    return manifest, file_identity(args.evidence / "manifest.json")["sha256"]


def bind_collection(collection, arm, evidence, manifest_digest, replay, replay_digest):
    require(ARM.fullmatch(arm) and arm not in RESERVED, "expected edited arm")
    capture = original_evidence(evidence, manifest_digest)
    require(capture["status"] == "captured", "fallback capture unavailable")
    require(DIGEST.fullmatch(replay_digest)
            and file_identity(replay / "manifest.json")["sha256"] == replay_digest,
            "replay manifest digest mismatch")
    replay_manifest = load(replay / "manifest.json")
    require(replay_manifest["schema"] == 1 and replay_manifest["phase"] == "replay"
            and replay_manifest["status"] == "exact_replay"
            and replay_manifest["original_sha256"] == manifest_digest
            and not compare(replay_manifest, capture),
            "exact offline replay is unavailable or differs")
    require(collection["schema"] == 1, "expected generation collection schema 1")
    stock, target = (collection["arms"][name] for name in ("stock", arm))
    require(stock["status"] == target["status"] == "collected", "expected collected arms")
    model_keys = ("model_sha256", "tokenizer_sha256")
    require(all(stock[key] == capture["stock"][key] and target[key] == capture["checkpoint"][key]
                for key in model_keys), "collection checkpoint identities differ from capture")
    require(REVISION.fullmatch(capture["stock"]["revision"] or "")
            and collection["metadata"]["revision"] == capture["stock"]["revision"],
            "collection stock revision differs from capture")
    require(all(item["template_sha256"] == capture["template_sha256"] for item in (stock, target)),
            "collection template differs from capture")
    bound = {"artifact": capture["artifact"], "fitting_corpus": capture["effective_rows"],
             "fallback_inputs": {"manifest_sha256": manifest_digest, "status": "exact_replay",
                                 "replay_sha256": replay_digest, "tokens_sha256": capture["tokens"]["sha256"],
                                 "sources": capture["sources"]}}
    require(all(key not in target or target[key] == value for key, value in bound.items()),
            "collection contains conflicting provenance")
    target.update(bound)
    return collection


def private_output(path):
    require(not path.is_symlink(), "output cannot be a symlink")
    path = path.resolve()
    require(not path.exists() and path.parent.is_dir(),
            "expected a new output under an existing private directory")
    if (ROOT / ".git").exists():
        require(not path.is_relative_to(ROOT), "use a private path outside the checkout")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("capture", "replay"):
        command = commands.add_parser(name)
        for field in ("artifact", "model", "checkpoint", "evidence"):
            command.add_argument("--" + field, required=True, type=Path)
        command.add_argument("--revision", help="pinned local stock revision when available")
        command.add_argument("--threads", type=int, default=4)
        if name == "replay":
            command.add_argument("--original", required=True, type=Path)
            command.add_argument("--original-sha256", required=True)
    command = commands.add_parser("bind")
    for field in ("collection", "evidence", "replay", "output"):
        command.add_argument("--" + field, required=True, type=Path)
    command.add_argument("--evidence-sha256", required=True)
    command.add_argument("--replay-sha256", required=True)
    command.add_argument("--arm", required=True)
    args = parser.parse_args()

    try:
        if args.command == "bind":
            output = private_output(args.output)
            report = bind_collection(load(args.collection), args.arm, args.evidence,
                                     args.evidence_sha256, args.replay, args.replay_sha256)
            write(output, report)
            return 0

        args.evidence = private_output(args.evidence)
        args.checkpoint = private_output(args.checkpoint)
        require(args.evidence != args.checkpoint, "use distinct evidence and checkpoint paths")
        require(args.threads > 0 and (args.revision is None or REVISION.fullmatch(args.revision)),
                "invalid stock revision or thread count")
        if args.revision is not None:
            require(args.model.resolve().name == args.revision, "model path does not match revision")
        with ZipFile(args.artifact) as archive:
            require(archive.namelist() == ["__main__.py"], "expected a standalone release ZIP")
        original = None
        if args.command == "replay":
            original = (args.original.resolve(),
                        original_evidence(args.original, args.original_sha256))
        manifest, digest = record(args, original)
        print(manifest["status"], digest)
        return 0 if manifest["status"] in ("captured", "exact_replay") else 1
    except (BadZipFile, KeyError, OSError, TypeError, ValueError) as error:
        parser.error(f"invalid fallback experiment input ({type(error).__name__})")


if __name__ == "__main__":
    raise SystemExit(main())
