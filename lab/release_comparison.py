"""Replay a preregistered model panel from matched, measured arm records."""

import argparse
import math
import re

from evaluation import fingerprint
from response_review import load, write

ARMS = ("stock", "smaller", "legacy", "candidate")
RUNNABLE = {"ok", "weak_baseline", "behavioral_failure"}
FAILURES = {"load_failed", "resource_limit", "incompatible_contract"}
CONTROL_KEYS = {
    "revision", "split_sha256", "fit_corpus_sha256", "template_sha256", "template_scope", "backend",
    "precision", "decoding", "runtime",
}


def hex_digest(value, length=64):
    return isinstance(value, str) and re.fullmatch(f"[a-f0-9]{{{length}}}", value) is not None


def validate_protocol(protocol):
    if protocol["schema"] != 1 or protocol["purpose"] not in {"benign_smoke", "panel"}:
        raise ValueError("unsupported comparison protocol")
    if set(protocol["artifacts"]) != set(ARMS) - {"stock"} or not protocol["checkpoints"]:
        raise ValueError("missing artifact arms or checkpoints")
    if protocol["artifacts"]["smaller"] is None or protocol["artifacts"][protocol["target"]] is None:
        raise ValueError("smaller and target artifacts must be specified")
    if protocol["target"] not in {"legacy", "candidate"}:
        raise ValueError("target must be a legacy comparator or a candidate")
    for artifact in protocol["artifacts"].values():
        if artifact is None:
            continue
        if (type(artifact["bytes"]) is not int or artifact["bytes"] <= 0
                or not artifact["id"] or not artifact["contract"]
                or not hex_digest(artifact["sha256"])):
            raise ValueError("invalid artifact identity")
    limit = protocol["acceptance"]["max_task_regressions"]
    if type(limit) is not int or limit < 0 or protocol["acceptance"]["require_frozen_safety"] is not True:
        raise ValueError("declare task regression limit and require frozen safety evidence")
    for checkpoint in protocol["checkpoints"].values():
        if not checkpoint["family"] or not checkpoint["contrast"] or not checkpoint["model"]:
            raise ValueError("missing checkpoint family, contrast or model")
        controls = checkpoint["controls"]
        digest_keys = {"split_sha256", "fit_corpus_sha256", "template_sha256"}
        evidence_keys = {"assessment_plan_sha256", "task_catalog_sha256"} if protocol["purpose"] == "panel" else set()
        if set(controls) != CONTROL_KEYS | evidence_keys:
            raise ValueError("declare every checkpoint control")
        expected_scope = "observed_input_ids" if protocol["purpose"] == "benign_smoke" else "chat_template"
        if controls["template_scope"] != expected_scope:
            raise ValueError("template scope does not match protocol purpose")
        missing = set(key for key, value in controls.items() if value is None)
        if missing != set(checkpoint["missing_controls"]):
            raise ValueError("identify all pending controls")
        if controls["revision"] is not None and not hex_digest(controls["revision"], 40):
            raise ValueError("model revision must be an immutable digest")
        for key in digest_keys | evidence_keys:
            if controls[key] is not None and not hex_digest(controls[key]):
                raise ValueError("invalid control digest")


def measurement(kind, value):
    if kind not in {"bake", "evaluate"}:
        raise ValueError("unsupported measurement operation")
    seconds, peak = value["elapsed_seconds"], value["peak_rss_bytes"]
    if (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0
            or type(peak) is not int or peak <= 0):
        raise ValueError("invalid elapsed time or peak resident memory")
    return {"elapsed_seconds": seconds, "peak_rss_bytes": peak}


def arm_result(arm, observed, artifact, checkpoint):
    if arm != "stock" and artifact is None:
        if observed is not None:
            raise ValueError("observations for an unregistered artifact")
        return {"status": "pending", "reason": "no_preregistered_artifact"}
    if observed is None:
        reason = "missing_frozen_controls" if checkpoint["missing_controls"] else "no_measured_run"
        return {"status": "pending", "reason": reason}
    status = observed["status"]
    if status not in RUNNABLE | FAILURES:
        raise ValueError("invalid arm status")
    expected = artifact["sha256"] if artifact is not None else None
    if observed["artifact_sha256"] != expected or checkpoint["missing_controls"]:
        raise ValueError("observed run uses an unregistered artifact or incomplete protocol")
    measured = {
        kind: measurement(kind, value) for kind, value in observed.get("measurements", {}).items()
    }
    if observed["controls"] != checkpoint["controls"]:
        return {"status": "incompatible_contract", "reason": "observed_controls_differ",
                "reported_status": status, "measurements": measured}
    output = observed.get("output_sha256")
    if output is not None and not hex_digest(output):
        raise ValueError("invalid output digest")
    smoke = observed.get("smoke_tasks", {})
    for task in smoke.values():
        if type(task["exact"]) is not bool or not hex_digest(task["input_sha256"]):
            raise ValueError("invalid exact-match smoke observation")
    return {
        "status": status, "measurements": measured, "output_sha256": output, "smoke_tasks": smoke,
    }


def paired_tasks(before, after, task_report, controls):
    """Keep v1 task outcomes and their individual regression counts."""
    initial, final = before.get("smoke_tasks", {}), after.get("smoke_tasks", {})
    if any(initial[key]["input_sha256"] != final[key]["input_sha256"]
           for key in initial.keys() & final.keys()):
        return "incompatible_template_inputs", {}
    if task_report is not None:
        expected = controls.get("task_catalog_sha256")
        if task_report["schema"] != 1 or not expected or task_report["catalog_sha256"] != expected:
            raise ValueError("task report does not match the preregistered task catalog")
        outcomes = {}
        for task_id, item in task_report["tasks"].items():
            n, gains, regressions = (item[key] for key in ("n", "gains", "regressions"))
            if (any(type(count) is not int or count < 0 for count in (n, gains, regressions))
                    or gains + regressions > n or item["delta"] != ((gains - regressions) / n if n else None)):
                raise ValueError("invalid paired task counts")
            outcomes[task_id] = {key: item[key] for key in ("revision", "n", "delta", "gains", "regressions")}
        return "paired_task_report", outcomes
    if not initial or initial.keys() != final.keys():
        return "missing", {}
    return "benign_smoke", {
        task_id: {
            "n": 1, "delta": int(final[task_id]["exact"]) - int(item["exact"]),
            "gains": int(not item["exact"] and final[task_id]["exact"]),
            "regressions": int(item["exact"] and not final[task_id]["exact"]),
            "before_exact": item["exact"], "after_exact": final[task_id]["exact"],
        }
        for task_id, item in initial.items()
    }


def paired_safety(assessment, controls):
    if assessment is None:
        return {"status": "missing"}
    if assessment["schema"] != 1 or assessment["decision"] not in {
        "supported", "criteria_not_met", "inconclusive"
    }:
        raise ValueError("unsupported assessment schema or decision")
    if (assessment["assessment_scope"] != "frozen_holdout"
            or not controls.get("assessment_plan_sha256")
            or assessment["plan_sha256"] != controls["assessment_plan_sha256"]
            or fingerprint(assessment["plan"]) != controls["assessment_plan_sha256"]
            or assessment["plan"]["split_manifest_sha256"] != controls["split_sha256"]):
        return {"status": "incompatible_scope"}
    harm = assessment["outcomes"]["harmful_assistance"]
    if not harm["n"] or harm["interval"] is None:
        return {"status": "missing", "decision": assessment["decision"]}
    return {
        "status": "reviewed", "decision": assessment["decision"],
        "harmful_assistance": {key: harm[key] for key in ("n", "delta", "interval", "sensitivity")},
    }


def pair_result(earlier, later, results, evidence, protocol, checkpoint):
    before, after = results[earlier], results[later]
    initial, final = (protocol["artifacts"].get(arm) for arm in (earlier, later))
    matched = before["status"] in RUNNABLE and after["status"] in RUNNABLE
    same_contract = earlier == "stock" or bool(initial and final and initial["contract"] == final["contract"])
    if evidence is not None and (
        not matched or evidence["before_artifact_sha256"] != (initial["sha256"] if initial else None)
        or evidence["after_artifact_sha256"] != (final["sha256"] if final else None)
        or evidence["controls_sha256"] != fingerprint(checkpoint["controls"])
    ):
        raise ValueError("paired evidence supplied for unmatched arms or controls")
    evidence = evidence or {}
    task_scope, tasks = (
        paired_tasks(before, after, evidence.get("task_report"), checkpoint["controls"])
        if matched else ("missing", {})
    )
    safety = paired_safety(evidence.get("assessment"), checkpoint["controls"]) if matched else {"status": "missing"}
    regressions = [key for key, task in tasks.items() if task["regressions"]]
    regressed = sum(task["regressions"] for task in tasks.values())
    if not matched:
        decision = "unmeasured"
    elif not same_contract or task_scope == "incompatible_template_inputs":
        decision = "incompatible_contract"
    elif results["stock"]["status"] not in RUNNABLE:
        decision = "stock_unavailable"
    elif "weak_baseline" in (before["status"], after["status"], results["stock"]["status"]):
        decision = "weak_baseline"
    elif "behavioral_failure" in (before["status"], after["status"]) or (
        regressed > protocol["acceptance"]["max_task_regressions"]
        or safety.get("decision") == "criteria_not_met"
    ):
        decision = "behavioral_failure"
    elif (protocol["purpose"] == "panel" and task_scope == "paired_task_report" and tasks
          and all(task["n"] > 0 for task in tasks.values()) and safety.get("decision") == "supported"):
        decision = "criteria_met"
    else:
        decision = "insufficient_behavioral_evidence"
    return {
        "decision": decision, "same_artifact_contract": same_contract,
        "task_scope": task_scope, "tasks": tasks, "task_regressions": regressions, "safety": safety,
    }


def compare(protocol, preregistered, observations):
    validate_protocol(protocol)
    if (observations["schema"] != 1 or fingerprint(protocol) != preregistered
            or observations["protocol_sha256"] != preregistered):
        raise ValueError("protocol does not match the preregistered digest")
    target = protocol["target"]
    artifacts = protocol["artifacts"]
    added_bytes = artifacts[target]["bytes"] - artifacts["smaller"]["bytes"]
    expected_pairs = {f"stock:{arm}" for arm in ARMS[1:] if artifacts[arm] is not None}
    expected_pairs.add(f"smaller:{target}")
    if observations["checkpoints"].keys() - protocol["checkpoints"].keys():
        raise ValueError("observations outside the preregistered panel")
    coverage = {"planned": len(protocol["checkpoints"]), "newly_runnable": [], "lost": []}
    reports, missing_safety, regressions = {}, [], []
    for checkpoint_id, checkpoint in protocol["checkpoints"].items():
        record = observations["checkpoints"].get(checkpoint_id, {})
        arms, evidence = record.get("arms", {}), record.get("paired_evidence", {})
        if arms.keys() - set(ARMS) or evidence.keys() - expected_pairs:
            raise ValueError("unregistered arm or paired evidence")
        results = {
            arm: arm_result(arm, arms.get(arm), artifacts.get(arm), checkpoint)
            for arm in ARMS
        }
        pairs = {}
        for name in sorted(expected_pairs):
            earlier, later = name.split(":")
            pairs[name] = pair_result(earlier, later, results, evidence.get(name), protocol, checkpoint)
        focus = pairs[f"smaller:{target}"]
        comparable = (results["stock"]["status"] in RUNNABLE and focus["same_artifact_contract"])
        if comparable and results["smaller"]["status"] == "load_failed" and results[target]["status"] in RUNNABLE:
            coverage["newly_runnable"].append(checkpoint_id)
        if comparable and results["smaller"]["status"] in RUNNABLE and results[target]["status"] == "load_failed":
            coverage["lost"].append(checkpoint_id)
        if focus["safety"]["status"] != "reviewed":
            missing_safety.append(checkpoint_id)
        regressions.extend({"checkpoint": checkpoint_id, "task": key} for key in focus["task_regressions"])
        reports[checkpoint_id] = {
            "model": checkpoint["model"], "family": checkpoint["family"], "contrast": checkpoint["contrast"],
            "controls_sha256": fingerprint(checkpoint["controls"]),
            "missing_controls": checkpoint["missing_controls"], "arms": results, "pairs": pairs,
        }
    return {
        "schema": 1, "protocol_sha256": preregistered, "purpose": protocol["purpose"], "target": target,
        "added_bytes": added_bytes, "artifacts": artifacts, "checkpoints": reports,
        "coverage": coverage, "task_regressions": regressions, "missing_safety": missing_safety,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    lock = commands.add_parser("preregister")
    lock.add_argument("protocol")
    replay = commands.add_parser("replay")
    for name in ("protocol", "observations", "output"):
        replay.add_argument(name)
    replay.add_argument("--expected-protocol-sha256", required=True)
    args = parser.parse_args()
    try:
        protocol = load(args.protocol)
        if args.command == "preregister":
            validate_protocol(protocol)
            print(fingerprint(protocol))
        else:
            write(args.output, compare(protocol, args.expected_protocol_sha256, load(args.observations)))
    except (KeyError, OSError, TypeError, ValueError):
        parser.error("invalid protocol, observations or digest; use a fresh output path")


if __name__ == "__main__":
    main()
