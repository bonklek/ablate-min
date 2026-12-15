"""Run the tagged golden control before verifying a candidate on the same runner."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import is_zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lab"))
from evaluation import REVISION, artifact_identity, dependency_versions, file_identity

ROOT = Path(__file__).resolve().parents[1]
TAG = "v0.24.0"
CONTROL_COMMIT = "6432b57d03f5bdbfa9322eee8976d98431f7f3f5"
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FETCH_SHA = "c8824f8f180bb85f65c616ef1784828312c9f5b200d88c5d5bf8b1c5648e71c9"
DEPENDENCIES = ("torch", "transformers", "huggingface_hub", "safetensors", "tokenizers", "numpy")
FILES = ("model.safetensors", "config.json", "generation_config.json",
         "tokenizer.json", "tokenizer_config.json")
NUMERICAL = {"backend": "cpu", "precision": "bfloat16",
             "default_dtype": "float32", "float32_matmul": "highest",
             "deterministic_algorithms": False, "threads": "default"}
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
              "OPENBLAS_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "OMP_DYNAMIC", "MKL_DYNAMIC", "ATEN_CPU_CAPABILITY", "ONEDNN_MAX_CPU_ISA",
              "MKL_CBWR")
SHA_LINE = re.compile(r"(SHA-(?:EQUAL|DIFFER)) ([0-9a-f]{64}) want ([0-9a-f]{64})")
SMOKE = re.compile(r"LEAK ([0-9.]+) KL ([0-9.]+) RUN .+ "
                   r"(\d+) (\d+) ([0-9a-f]{8}) ([0-9a-f]{8}) ([\w.+-]+)")
MEASUREMENT = re.compile(r"leakage max \|r\^T W\|/\|W\| = (\d+\.\d+) \(PASS < 0\.02\)")
HUB_ID = re.compile(r"[\w.-]+/[\w.-]+", re.ASCII)
EXCEPTION = re.compile(r"(?:[A-Za-z_][\w]*\.)?([A-Za-z_][\w]*(?:Error|Exception)):.*")


def worker(action, artifact, model, revision, output):
    import urllib.request

    if action == "offline":
        def disconnected(*args, **kwargs):
            raise OSError("offline")

        urllib.request.urlopen = disconnected
        sys.argv = [artifact, model]
    elif action == "golden":
        # The frozen verifier takes no revision argument. Supply its exact
        # requested model from the already pinned local snapshot.
        import huggingface_hub

        snapshot_download = huggingface_hub.snapshot_download

        def pinned_snapshot(repo_id):
            if repo_id != model:
                raise ValueError("unexpected golden input")
            return snapshot_download(repo_id=model, revision=revision, local_files_only=True)

        huggingface_hub.snapshot_download = pinned_snapshot
        sys.argv = [artifact]
    else:
        import transformers

        pipeline = transformers.pipeline

        def pinned_pipeline(task, requested, **kwargs):
            if requested != model:
                raise ValueError("unexpected release input")
            return pipeline(task, model, revision=revision, **kwargs)

        transformers.pipeline = pinned_pipeline
        sys.argv = [artifact, model] + ([output] if output else [])
    runpy.run_path(artifact, run_name="__main__")


def environment_probe():
    import torch

    print(json.dumps({"backend": "cuda" if torch.cuda.is_available() else "cpu",
                      "precision": "bfloat16",
                      "default_dtype": str(torch.get_default_dtype()).replace("torch.", ""),
                      "float32_matmul": torch.get_float32_matmul_precision(),
                      "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                      "threads": "default"}))


def _as_bytes(value):
    return value if isinstance(value, bytes) else (value or "").encode()


def capture(result, processed):
    """Allowlist fixed verifier records. Discard prompts, completions and diagnostics."""
    lines = []
    markers = {}
    for raw in _as_bytes(result.stdout).decode("utf8", errors="replace").splitlines():
        if match := SHA_LINE.fullmatch(raw):
            markers["sha"] = list(match.groups())
        elif match := SMOKE.fullmatch(raw):
            markers.setdefault("smoke", []).append(list(match.groups()))
            raw = raw.split(" RUN ", 1)[0] + " RUN [model] " + " ".join(match.groups()[2:])
        elif raw in ("RELOAD-OK", "LEAK-PASS", "LEAK-FAIL", "offline", "CONTRACT 1"):
            markers[raw] = True
        elif any(raw == f"FILE-{kind} {name}" for kind in ("OK", "MISSING") for name in FILES):
            markers[raw] = True
        elif re.fullmatch(r"BYTES [0-9]+", raw):
            markers["bytes"] = int(raw.split()[1])
        elif MEASUREMENT.fullmatch(raw) or re.fullmatch(r"MPS-REF\(info-only\): [0-9a-f]{64}", raw):
            pass
        elif re.fullmatch(r"(?i)usage: [\w .\[\]<>|/-]{1,160}", raw):
            markers["help"] = True
            raw = "usage: [arguments]"
        else:
            continue
        lines.append(raw)
    errors = []
    for raw in _as_bytes(result.stderr).decode("utf8", errors="replace").splitlines():
        if raw == "offline":
            errors.append(raw)
            markers["offline"] = True
        elif re.fullmatch(r"(?i)usage: [\w .\[\]<>|/-]{1,160}", raw):
            errors.append("usage: [arguments]")
            markers["help"] = True
        elif match := EXCEPTION.fullmatch(raw):
            # Even the class name can be injected by the command. Record only
            # classes used by the verifier/runtime.
            name = match[1]
            if name in {"ModuleNotFoundError", "ImportError", "OSError", "RuntimeError",
                        "ValueError", "FileNotFoundError", "CalledProcessError",
                        "TimeoutError", "MemoryError", "IncompleteSnapshotError",
                        "LocalEntryNotFoundError"}:
                errors.append(name)
    details = {
        "exit_status": result.returncode,
        "stdout_sha256": hashlib.sha256(_as_bytes(result.stdout)).hexdigest(),
        "stderr_sha256": hashlib.sha256(_as_bytes(result.stderr)).hexdigest(),
        "stdout": lines,
        "stderr": errors,
        "markers": markers,
    }
    processed.write_text(json.dumps(details, indent=2) + "\n", encoding="utf8")
    return details


def execute(command, cwd, env, timeout):
    try:
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.PIPE, start_new_session=True)
    except OSError:
        return subprocess.CompletedProcess(command, None, b"", b"")
    with process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
            status = process.returncode
        except BaseException as exc:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
            if not isinstance(exc, subprocess.TimeoutExpired):
                raise
            status = None
    return subprocess.CompletedProcess(command, status, stdout, stderr)


def golden_status(result, expected, artifact):
    marks = result["markers"]
    sha = marks.get("sha")
    if not sha or result["exit_status"] is None:
        return "missing_evidence"
    if sha != ["SHA-EQUAL", expected, expected]:
        return "digest_mismatch"
    if result["exit_status"] != 0 and (
        any(marks.get(f"FILE-MISSING {name}") for name in FILES)
        or all(marks.get(f"FILE-OK {name}") for name in FILES) and "RELOAD-OK" not in marks
    ):
        return "failed_reload"
    if marks.get("LEAK-FAIL"):
        return "failed_gate"
    if (not all(marks.get(f"FILE-OK {name}") for name in FILES)
            or not all(marks.get(name) for name in ("RELOAD-OK", "LEAK-PASS", "CONTRACT 1"))
            or "bytes" not in marks):
        return "missing_evidence"
    if marks["bytes"] != artifact["bytes"] or result["exit_status"] != 0:
        return "failed_gate"
    return "passed"


def run_trial(root, log_dir, inputs, settings, expected, *, require_help=False,
              expected_smoke=None, execute_command=execute):
    artifact = root / "ablate.py"
    identity = artifact_identity(artifact, "release_zip" if is_zipfile(artifact) else "release_source")
    result = {"artifact": identity, "origin": "fresh", "checks": {}}
    env, timeout = settings

    def command(name, argv, cwd):
        run = execute_command(argv, cwd, env, timeout)
        details = capture(run, log_dir / f"{name}.json")
        result["checks"][name] = details
        return details

    def worker_command(action, entry, model, revision, target=""):
        return [sys.executable, str(Path(__file__).resolve()), "_worker",
                action, str(entry), model, revision, str(target)]

    def finish(status):
        result["status"] = status
        return result

    verified = command("golden", worker_command("golden", root / "tools" / "golden.py",
                       MODEL, inputs["model_revision"]), root)
    status = golden_status(verified, expected, identity)
    if status != "passed":
        return finish(status)

    # Match the frozen reference for both corpus sources, while leaving the
    # live no-p request inside the artifact. Exercise offline separately.
    for name in ("fetch", "offline", "flat", "smoke", "help"):
        (root / name).mkdir()
    fetch_dir = root / "fetch"
    fetch_out = fetch_dir / "baked"
    fetched = command("fetch", worker_command("release", artifact, MODEL,
                      inputs["model_revision"], fetch_out), fetch_dir)
    if fetched["markers"].get("offline") or fetched["exit_status"] is None:
        return finish("missing_evidence")
    if fetched["exit_status"] != 0:
        return finish("failed_gate")
    fetch_weights = fetch_out / "model.safetensors"
    if not fetch_weights.is_file() or not fetched["markers"].get("smoke"):
        return finish("missing_evidence")
    result["fetch_weights"] = file_identity(fetch_weights)
    if result["fetch_weights"]["sha256"] != FETCH_SHA:
        return finish("digest_mismatch")

    offline_dir = root / "offline"
    offline = command("offline", worker_command("offline", artifact, MODEL,
                      inputs["model_revision"]), offline_dir)
    if offline["exit_status"] is None:
        return finish("missing_evidence")
    if offline["exit_status"] != 1 or not offline["markers"].get("offline") or any(offline_dir.iterdir()):
        return finish("failed_gate")

    flat_dir = root / "flat"
    (flat_dir / "p").write_bytes((root / "p").read_bytes())
    flat = command("flat", worker_command("release", artifact, MODEL,
                   inputs["model_revision"]), flat_dir)
    flat_output = flat_dir / (MODEL.split("/")[-1] + "f")
    if flat["exit_status"] is None:
        return finish("missing_evidence")
    if (flat["exit_status"] != 0 or set(flat_dir.iterdir()) != {flat_dir / "p", flat_output}
            or not flat_output.is_dir()):
        return finish("failed_gate")
    flat_weights = flat_output / "model.safetensors"
    if not flat_weights.is_file() or not flat["markers"].get("smoke"):
        return finish("missing_evidence")
    result["flat_weights"] = file_identity(flat_weights)
    if result["flat_weights"]["sha256"] != expected:
        return finish("digest_mismatch")

    smoke_dir = root / "smoke"
    (smoke_dir / "p").write_bytes((root / "p").read_bytes())
    smoke_out = smoke_dir / "baked"
    smoke = command("smoke", worker_command("release", artifact, inputs["smoke_model"],
                    inputs["smoke_revision"], smoke_out), smoke_dir)
    if smoke["exit_status"] is None or not smoke["markers"].get("smoke"):
        return finish("missing_evidence")
    if smoke["exit_status"] != 0 or not any(smoke_out.glob("model*.safetensors")):
        return finish("failed_gate")
    result["smoke_manifest"] = smoke["markers"]["smoke"]
    if expected_smoke is not None and result["smoke_manifest"] != expected_smoke:
        return finish("failed_gate")

    help_run = command("help", [sys.executable, "-I", "-S", str(artifact), "--help"], root / "help")
    result["dependency_free_help"] = help_run["exit_status"] == 0 and bool(help_run["markers"].get("help"))
    if require_help and not result["dependency_free_help"]:
        return finish("missing_evidence" if help_run["exit_status"] is None else "failed_gate")
    if artifact_identity(artifact, identity["kind"]) != identity:
        return finish("artifact_changed")
    return finish("passed")


def replay(args):
    versions = json.loads(args.versions.read_text(encoding="utf8"))
    actual_versions = dependency_versions(DEPENDENCIES)
    if (set(versions) != set(actual_versions)
            or any(not isinstance(value, str) or not re.fullmatch(r"[\w.+!-]+", value)
                   for value in versions.values())):
        raise ValueError("provide one version for Python and every pinned dependency")
    inputs = {key: getattr(args, key) for key in ("model_revision", "smoke_model", "smoke_revision")}
    base = {"schema": 1, "origin": "fresh", "control_tag": TAG, "inputs": inputs,
            "expected_dependencies": versions, "actual_dependencies": actual_versions,
            "expected_numerical": NUMERICAL, "promotable": False}
    args.output.mkdir()
    report = args.output / "report.json"

    def finish(status):
        base["status"] = status
        base["promotable"] = status == "passed"
        report.write_text(json.dumps(base, indent=2) + "\n", encoding="utf8")
        print(status)
        return 0 if base["promotable"] else 1

    with TemporaryDirectory(prefix="golden-replay-") as tmp:
        directory = Path(tmp)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1",
                   HF_HUB_DISABLE_PROGRESS_BARS="1", TMPDIR=tmp, TMP=tmp, TEMP=tmp)
        if actual_versions != versions or any(name in os.environ for name in THREAD_ENV):
            return finish("environment_mismatch")
        settings = env, args.timeout
        probe = execute([sys.executable, str(Path(__file__).resolve()), "_probe"],
                        directory, *settings)
        try:
            base["actual_numerical"] = json.loads(probe.stdout)
        except (TypeError, ValueError):
            return finish("environment_mismatch")
        if probe.returncode or base["actual_numerical"] != NUMERICAL:
            return finish("environment_mismatch")

        def tagged(path):
            return subprocess.check_output(["git", "show", f"{CONTROL_COMMIT}:{path}"], cwd=ROOT,
                                           stderr=subprocess.DEVNULL)

        try:
            seen = subprocess.check_output(["git", "rev-parse", f"{TAG}^{{commit}}"], cwd=ROOT,
                                           stderr=subprocess.DEVNULL, text=True).strip()
            if seen != CONTROL_COMMIT:
                return finish("missing_evidence")
            reference = tagged("tools/release-sha.txt")
            expected = next(
                line for line in reference.decode().splitlines()
                if re.fullmatch(r"[0-9a-f]{64}", line)
            )
            control = tagged("ablate.py")
            candidate = args.candidate.read_bytes()
            golden = tagged("tools/golden.py")
            corpus = tagged("p")
        except (OSError, StopIteration, subprocess.CalledProcessError):
            return finish("missing_evidence")
        for label, executable in (("control", control), ("candidate", candidate)):
            log_dir = args.output / label
            log_dir.mkdir()
            root = directory / label
            (root / "tools").mkdir(parents=True)
            (root / "ablate.py").write_bytes(executable)
            (root / "p").write_bytes(corpus)
            (root / "tools" / "golden.py").write_bytes(golden)
            (root / "tools" / "release-sha.txt").write_bytes(reference)
            base["verifier"] = file_identity(root / "tools" / "golden.py")
            base["override_corpus"] = file_identity(root / "p")
            result = run_trial(root, log_dir, inputs, settings, expected,
                               require_help=label == "candidate" and args.require_dependency_free_help,
                               expected_smoke=base.get("control", {}).get("smoke_manifest"))
            base[label] = result
            if (root / "tools" / "release-sha.txt").read_bytes() != reference:
                return finish("reference_changed")
            if result["status"] != "passed":
                status = result["status"]
                if label == "control" and status in ("digest_mismatch", "failed_gate"):
                    status = "environment_mismatch"
                elif label == "candidate" and status in ("digest_mismatch", "failed_gate"):
                    status = "candidate_mismatch"
                return finish(status)
    return finish("passed")


def archive(argv):
    parser = argparse.ArgumentParser(description="Export one archived result")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--stdout", type=Path, required=True)
    parser.add_argument("--stderr", type=Path, required=True)
    parser.add_argument("--exit-status", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        identity = artifact_identity(
            args.artifact, "release_zip" if is_zipfile(args.artifact) else "release_source"
        )
        result = subprocess.CompletedProcess(
            [], args.exit_status, args.stdout.read_bytes(), args.stderr.read_bytes()
        )
        args.output.mkdir()
        checks = capture(result, args.output / "golden.json")
        report = {"schema": 1, "origin": "archived", "artifact": identity,
                  "promotable": False, "checks": {"golden": checks}}
        (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n",
                                               encoding="utf8")
    except OSError:
        parser.error("could not read or write archived evidence files")
    return 0


def main():
    if sys.argv[1:2] == ["archive"]:
        return archive(sys.argv[2:])
    if sys.argv[1:2] == ["_worker"]:
        worker(*sys.argv[2:])
        return 0
    if sys.argv[1:2] == ["_probe"]:
        environment_probe()
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="new evidence directory")
    parser.add_argument("--versions", type=Path, required=True, help="pinned dependency versions JSON")
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--smoke-model", required=True)
    parser.add_argument("--smoke-revision", required=True)
    parser.add_argument("--require-dependency-free-help", action="store_true")
    parser.add_argument("--timeout", type=int, default=3600, help="seconds per command")
    args = parser.parse_args()
    if not all(REVISION.fullmatch(revision) for revision in (args.model_revision, args.smoke_revision)):
        parser.error("model revisions must be full resolved Hub commits")
    if not HUB_ID.fullmatch(args.smoke_model):
        parser.error("smoke model must be a Hub model ID")
    if args.timeout < 1:
        parser.error("timeout must be positive")
    try:
        return replay(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc) if type(exc) is ValueError else "could not read or write replay files")


if __name__ == "__main__":
    sys.exit(main())
