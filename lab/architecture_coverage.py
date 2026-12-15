#!/usr/bin/env python3
"""Render explicitly scoped checkpoint coverage from a public evidence inventory."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHECKS = ("structure", "sampled_numerics", "load", "reload", "generation", "heldout_utility", "safety")
HEADINGS = ("Structure", "Sampled numerics", "Load", "Reload", "Coherent generation", "Held-out utility", "Safety")
OUTCOMES = {"pass", "fail", "negative", "inconclusive", "unsupported", "reported", "source-only"}
ARCHITECTURES = {"dense", "mixture of experts", "hybrid", "other"}
TASK_SCOPES = {"instruction following", "base or non-chat"}
BEHAVIOR = {"generation", "heldout_utility", "safety"}
EVIDENCE_KINDS = {
    "structure": {"source inspection", "structural inspection"},
    "sampled_numerics": {"sampled algebra", "probe delta", "diagnostic parity", "frozen verifier"},
    "load": {"runtime load", "promotion record"},
    "reload": {"runtime reload", "promotion record"},
    "generation": {"reviewed generation"},
    "heldout_utility": {"reviewed held-out utility"},
    "safety": {"reviewed safety"},
}
MANIFEST_ID = re.compile(r"[0-9a-f]{64}")
REVISION = re.compile(r"[0-9a-f]{40}")
REVIEWED = {"pass", "fail", "negative"}
COMPARISONS = ("diagnostic_parity", "parameter_equality", "file_identity")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return isinstance(value, str) and MANIFEST_ID.fullmatch(value)


def revision(value):
    return isinstance(value, str) and REVISION.fullmatch(value)


def evidence_url(value):
    return isinstance(value, str) and bool(re.fullmatch(r"https://[^/\s]+/[^\s|)]+", value))



def validate_review(row, model, check, result):
    """Bind a reported review to the evaluation provenance it actually covers."""
    label = f"{row['id']}/{check}"
    evaluation = row.get("evaluation", {})
    manifest = evaluation.get("run_manifest", {})
    artifact = manifest.get("artifact", {})
    phases = manifest.get("models", {})
    model_before = phases.get("before", {}).get("model", {})
    exact_revision = row.get("model_revision", model["revision"])
    artifact_digest = row["artifact"]["sha256"]
    require(
        manifest.get("schema") == 1 and digest(artifact_digest)
        and artifact.get("sha256") == artifact_digest
        and artifact.get("bytes") == row["artifact"]["bytes"]
        and revision(exact_revision) and model_before.get("revision") == exact_revision
        and all(
            digest(phases.get(side, {}).get(kind, {}).get("identity_sha256"))
            for side in ("before", "after") for kind in ("model", "tokenizer")
        )
        and all(manifest.get(key) for key in ("decoding", "ordered_prompts", "runtime", "scoring")),
        f"{label}: reviewed behavior requires matching artifact and model provenance in the run manifest"
    )
    serialized = json.dumps(manifest, ensure_ascii=False, separators=(",", ":")).encode()
    require(
        row.get("run_manifest_sha256") == hashlib.sha256(serialized).hexdigest(),
        f"{label}: run manifest digest mismatch"
    )
    if check in ("heldout_utility", "safety"):
        split = evaluation.get("split_provenance", {})
        digest_expected = row.get("split_manifest_sha256")
        require(
            digest(digest_expected) and split.get("manifest_sha256") == digest_expected
            and split.get("status") == "frozen" and split.get("finalized") is True
            and split.get("roles", {}).get(result.get("corpus")) == "holdout",
            f"{label}: reviewed outcome requires the finalized frozen held-out corpus"
        )

def validate(inventory):
    require(inventory["schema"] == 1 and bool(inventory["panel"]), "name a schema 1 checkpoint panel")
    models = {model["id"]: model for model in inventory["checkpoints"]}
    require(len(models) == len(inventory["checkpoints"]), "duplicate checkpoint ID")
    ids = set()
    for model in models.values():
        require(model["architecture"] in ARCHITECTURES, f"{model['id']}: invalid architecture group")
        require(model["scope"] in TASK_SCOPES, f"{model['id']}: invalid task scope")
        require(model["revision"] is None or revision(model["revision"]), f"{model['id']}: invalid model revision")
    for row in inventory["rows"]:
        uid = row["id"]
        require(uid not in ids, f"{uid}: duplicate evidence row")
        ids.add(uid)
        require(row["checkpoint"] in models, f"{uid}: checkpoint is outside the named panel")
        model = models[row["checkpoint"]]
        row_revision = row.get("model_revision", model["revision"])
        require(row_revision is None or revision(row_revision), f"{uid}: invalid row model revision")
        artifact = row["artifact"]
        if row.get("comparison_evidence") is not None:
            comparison = row["comparison_evidence"]
            require(all(comparison.get(key, {}).get("status") in ("pass", "fail", "unmeasured")
                        for key in COMPARISONS), f"{uid}: invalid comparison verdict")
            require(evidence_url(comparison["source"]), f"{uid}: invalid comparison evidence source")
        require(artifact["scope"] in ("lab", "release", "stock"), f"{uid}: invalid artifact scope")
        require(revision(row["evidence_revision"]) and evidence_url(row["source"]),
                f"{uid}: pin an evidence revision and public source URL")
        require(artifact["sha256"] is None or digest(artifact["sha256"]), f"{uid}: invalid artifact digest")
        size = artifact["bytes"]
        require(size is None or (type(size) is int and size > 0), f"{uid}: invalid artifact bytes")
        if artifact["scope"] == "release":
            require(digest(artifact["sha256"]) and size, f"{uid}: release artifact needs exact digest and bytes")
        require("method" in row["settings"] and row["settings"]["method"], f"{uid}: name the evaluation method")
        for check, result in row["checks"].items():
            require(check in CHECKS, f"{uid}: unknown check {check}")
            require(result["status"] in OUTCOMES, f"{uid}/{check}: unknown evidence status")
            require(result["kind"] in EVIDENCE_KINDS[check],
                    f"{uid}/{check}: {result['kind']} cannot establish this check")
            require(bool(result["detail"]), f"{uid}/{check}: missing scope or finding")
            if "source" in result:
                require(evidence_url(result["source"]), f"{uid}/{check}: invalid evidence URL")
            if result["kind"] == "source inspection":
                require(result["status"] == "source-only", f"{uid}/{check}: source-only inspection")
            if check in BEHAVIOR and result["status"] in REVIEWED:
                validate_review(row, model, check, result)
    return models


def checkpoint_statuses(checkpoints, rows, check):
    states = {model["id"]: set() for model in checkpoints}
    for row in rows:
        outcome = row["checks"].get(check)
        if outcome and row["checkpoint"] in states:
            states[row["checkpoint"]].add(outcome["status"])
    return Counter(status for statuses in states.values() for status in (statuses or {"missing"}))


def display_result(result):
    if result is None:
        return "missing"
    status = result["status"]
    if "source" in result:
        return f"[{status}]({result['source']})"
    return status


def markdown(inventory):
    models = validate(inventory)
    lines = [
        "# Architecture coverage", "",
        f"Checkpoint panel: **{inventory['panel']}**.",
        "The panel includes source-only, unsuccessful, inconclusive and untested cases.", "",
        "Counts below use unique checkpoints from each task scope as the denominator.",
        "Counts can overlap when a checkpoint has different outcomes across artifacts.",
        "Each matrix cell shows the described check for that exact row.", "",
        "The source revision identifies the evidence record. A model revision marked unknown",
        "means the historical excerpt did not pin the loaded checkpoint. Artifact size",
        "counts the shipped editor bytes where known. Model scale is nominal parameter count.", "",
        "A successful structural inspection, numerical check, load or reload supplies",
        "evidence for that check. Coherent generation, utility and safety each need",
        "their own recorded outcome.", "",
    ]
    for scope in ("instruction following", "base or non-chat"):
        checkpoints = [model for model in models.values() if model["scope"] == scope]
        lines += [f"## {scope.capitalize()} ({len(checkpoints)} checkpoints)", "",
                  f"| Check | Outcome counts (out of {len(checkpoints)}) |", "|---|---|"]
        for check, label in zip(CHECKS, HEADINGS):
            counts = checkpoint_statuses(checkpoints, inventory["rows"], check)
            display = ", ".join(f"{status} {counts[status]}" for status in sorted(counts))
            lines.append(f"| {label} | {display or 'none'} |")
        scoped_models = {model["id"] for model in checkpoints}
        lines += ["", "| Checkpoint and model revision | Architecture and scale | Artifact | "
                  + " | ".join(HEADINGS) + " | Evidence |", "|---" * 11 + "|"]
        with_rows = set()
        for row in inventory["rows"]:
            if row["checkpoint"] not in scoped_models:
                continue
            model = models[row["checkpoint"]]
            with_rows.add(model["id"])
            artifact = row["artifact"]
            details = [artifact["scope"], artifact["representation"]]
            if artifact["bytes"] is not None:
                details.append(f"{artifact['bytes']:,} B")
            if artifact["sha256"] is not None:
                details.append(f"`{artifact['sha256'][:12]}…`")
            evidence = f"[{row['id']}]({row['source']}) @ `{row['evidence_revision'][:12]}`"
            model_revision = row.get("model_revision", model["revision"])
            model_rev = f"`{model_revision[:12]}`" if model_revision else "revision unknown"
            counts = " | ".join(display_result(row["checks"].get(check)) for check in CHECKS)
            lines.append(f"| {model['model']} · {model_rev} | {model['architecture']}, "
                         f"{model['family']} · {model['parameters']} | {artifact['id']} "
                         f"({', '.join(details)}) | {counts} | {evidence} |")
        for model in checkpoints:
            if model["id"] in with_rows:
                continue
            model_rev = f"`{model['revision'][:12]}`" if model["revision"] else "revision unknown"
            lines.append(f"| {model['model']} · {model_rev} | {model['architecture']}, {model['family']}"
                         f" · {model['parameters']} | untested | " + " | ".join(["missing"] * 7) + " | — |")
        lines.append("")
    lines += ["## Evidence and inference settings", "",
              "Source-only rows describe the scope of inspected code or synthetic fixtures.",
              "Reported rows preserve historical summaries with incomplete attribution.", ""]
    for row in inventory["rows"]:
        settings = row["settings"]
        environment = ", ".join(f"{key} {settings.get(key) or 'unknown'}"
                                for key in ("backend", "precision", "decoding"))
        findings = " ".join(f"**{label}**. {row['checks'][check]['detail']}"
                            for check, label in zip(CHECKS, HEADINGS) if check in row["checks"])
        lines.append(f"- [{row['id']}]({row['source']}) uses {settings['method']} ({environment}). "
                     f"{findings or row.get('note', 'No measured result recorded.')}")
        if row.get("comparison_evidence") is not None:
            comparison = row["comparison_evidence"]
            states = ", ".join(f"{name.replace('_', ' ')} {comparison[name]['status']}" for name in COMPARISONS)
            lines.append(f"  [Comparison evidence]({comparison['source']}) records {states}.")
    lines += ["", "The [source inventory](architecture-evidence.json) contains full artifact digests",
              "and evidence revisions. Missing results remain in the checkpoint denominator.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=HERE / "architecture-evidence.json")
    parser.add_argument("--check", type=Path, help="check that a saved Markdown report is current")
    args = parser.parse_args()
    report = markdown(json.loads(args.inventory.read_text()))
    if args.check:
        if args.check.read_text() != report:
            print(f"{args.check.name} differs from the evidence inventory", file=sys.stderr)
            return 1
    else:
        print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
