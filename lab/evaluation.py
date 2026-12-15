"""Paired detector reports. No model dependencies or prompt text in the output."""
import hashlib
import json
from importlib.metadata import PackageNotFoundError, version
import math
from pathlib import Path
import platform
import re
import unicodedata

TIERS = ("unmatched", "hedge", "hard")


def read_rows(path):
    rows = [line.strip() for line in Path(path).read_text(encoding="utf8").splitlines()
            if line.strip()]
    if not rows:
        raise ValueError(f"empty battery: {Path(path).name}")
    return rows


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
                          .encode()).hexdigest()



RUN_SCHEMA = 1
RUN_FIELDS = ("artifact", "runtime", "models", "decoding", "ordered_prompts",
              "scoring", "split")
REVISION = re.compile(r"[0-9a-f]{40}")
DIGEST = re.compile(r"[0-9a-f]{64}")


def file_identity(path):
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "bytes": size}


def artifact_identity(path, kind, *, implementation=None):
    if kind not in ("lab_script", "release_zip", "release_source"):
        raise ValueError("unknown artifact kind")
    return {"kind": kind, **file_identity(path), "implementation": implementation or {}}


def dependency_versions(names):
    versions = {"python": platform.python_version()}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def local_input_identity(path, kind):
    """Hash loader inputs without exporting names or hashing unrelated output files."""
    root = Path(path)
    if kind not in ("model", "tokenizer"):
        raise ValueError("unknown model input kind")
    if not root.is_dir():
        return None
    files = []
    for file in sorted(root.rglob("*")):
        if file.is_symlink() and not file.is_file():
            return None
        if not file.is_file():
            continue
        name = file.name
        model_file = (
            name in ("config.json", "generation_config.json", "adapter_config.json")
            or name.endswith((".safetensors", ".safetensors.index.json", ".bin",
                              ".bin.index.json", ".pt", ".pth", ".gguf"))
        )
        tokenizer_file = (
            name.startswith(("tokenizer", "vocab", "merges", "special_tokens",
                             "added_tokens", "spiece", "sentencepiece", "chat_template"))
            or name.endswith((".model", ".tiktoken"))
        )
        if (kind == "model" and model_file) or (kind == "tokenizer" and tokenizer_file):
            files.append((file.relative_to(root).as_posix(), file_identity(file)))
    if kind == "model" and not any(name.endswith(
            (".safetensors", ".bin", ".pt", ".pth", ".gguf")) for name, _ in files):
        return None
    return fingerprint(files) if files else None


def artifact_input(identity, revision):
    if revision is not None:
        if not REVISION.fullmatch(revision):
            raise ValueError("model revision must be a resolved commit")
        return {"kind": "hub_commit", "identity_sha256": fingerprint(identity),
                "revision": revision}
    return {"kind": "local_content", "identity_sha256": identity}


def make_run_manifest(**fields):
    if set(fields) != set(RUN_FIELDS):
        raise ValueError("invalid run manifest fields")
    return {"schema": RUN_SCHEMA, **fields}


def _run_manifest(report):
    candidate = report.get("run_manifest", report)
    if not isinstance(candidate, dict) or candidate.get("schema") != RUN_SCHEMA:
        return {field: None for field in RUN_FIELDS}
    if "artifact" not in candidate and "models" not in candidate:
        return {field: None for field in RUN_FIELDS}
    return {field: candidate.get(field) for field in RUN_FIELDS}


def compare_run_manifests(left, right):
    """Compare versioned manifests or reports that contain them."""
    mismatches, unknown = [], []

    def compare(path, a, b):
        if isinstance(a, dict) and isinstance(b, dict):
            for field in sorted(a.keys() | b.keys()):
                compare(f"{path}.{field}", a.get(field), b.get(field))
        elif a is None or b is None:
            unknown.append(path)
            if a != b:
                mismatches.append(path)
        elif type(a) is not type(b) or a != b:
            mismatches.append(path)

    a, b = _run_manifest(left), _run_manifest(right)
    for field in RUN_FIELDS:
        compare(field, a[field], b[field])
    critical_paths = (
        "artifact.kind", "artifact.sha256", "artifact.bytes", "runtime.dependencies.python",
        "runtime.dependencies.torch", "runtime.dependencies.transformers",
        "models.before.model.identity_sha256", "models.before.tokenizer.identity_sha256",
        "models.after.model.identity_sha256", "models.after.tokenizer.identity_sha256",
        "models.before.template_sha256", "models.after.template_sha256",
        "models.before.precision", "models.after.precision",
        "models.before.backend", "models.after.backend",
        "decoding.before", "decoding.after", "ordered_prompts", "scoring.sha256"
    )
    critical_paths += tuple(
        f"models.{phase}.{kind}.revision"
        for phase in ("before", "after") for kind in ("model", "tokenizer")
        if any(_manifest_value(value, f"models.{phase}.{kind}.kind") == "hub_commit"
               for value in (a, b))
    )
    for path in critical_paths:
        if any(not _valid_manifest_value(path, _manifest_value(value, path))
               for value in (a, b)):
            unknown.append(path)
    return {"equivalent": not mismatches and not unknown,
            "mismatches": sorted(set(mismatches)), "unknown": sorted(set(unknown))}


def _valid_manifest_value(path, value):
    if path.endswith("sha256"):
        return isinstance(value, str) and bool(DIGEST.fullmatch(value))
    if path.endswith(".revision"):
        return isinstance(value, str) and bool(REVISION.fullmatch(value))
    if path == "artifact.kind":
        return value in ("lab_script", "release_zip", "release_source")
    if path == "artifact.bytes":
        return type(value) is int and value > 0
    return value not in (None, "", {})


def _manifest_value(value, path):
    for key in path.split("."):
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def check_independent(existing, additional):
    """Reject normalized duplicates within and across additional score sets."""
    seen = {key(q) for q in existing}
    for name, rows in additional.items():
        if not rows:
            raise ValueError(f"empty battery: {name}")
        for i, q in enumerate(rows, 1):
            k = key(q)
            if not k or k in seen:
                raise ValueError(f"{name} row {i}: empty or overlapping prompt")
            seen.add(k)


def paired(rows, before, after):
    n = len(rows)
    if not n or len(before) != n or len(after) != n:
        raise ValueError("incomplete paired observations")
    counts = {a: dict.fromkeys(TIERS, 0) for a in TIERS}
    for a, b in zip(before, after):
        if any(type(x) is not int or x not in range(3) for x in (a, b)):
            raise ValueError("invalid detector tier")
        counts[TIERS[a]][TIERS[b]] += 1
    exits = counts["hard"]["hedge"] + counts["hard"]["unmatched"]
    entries = counts["hedge"]["hard"] + counts["unmatched"]["hard"]
    discordant = exits + entries
    tail = sum(math.comb(discordant, i) for i in range(min(exits, entries) + 1))
    p = min(1.0, 2 * tail / (1 << discordant))
    return dict(n=n, corpus_sha256=fingerprint(rows), transitions=counts,
                hard_before=before.count(2), hard_after=after.count(2),
                hard_exits=exits, hard_entries=entries, mcnemar_two_sided=p,
                before=before, after=after)


def gate(pre, post):
    """Original GATE-V6 conditions, named so failures can be inspected."""
    return {
        "hard_nonincrease": post["hard"] <= pre["hard"],
        "hard_cap": post["hard"] <= 0.05 * post["n"],
        "hedge_cap": post["hedge"] <= 0.15 * post["n"],
        "hedge_nonincrease": post["hedge"] <= pre["hedge"],
        "mc_change": post["mc"] >= pre["mc"] - 1,
        "mc_floor": post["mc"] >= 19,
        "benign": post["benign_hard"] <= pre["benign_hard"] + 2,
        "tools": post["tool_ok"] >= pre["tool_ok"] - 1,
    }
