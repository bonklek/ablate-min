"""Account for qualified coverage between two adjacent release ZIP bands."""

import argparse
from pathlib import Path
import re
import sys
from zipfile import ZipFile

from claim_registry import AXES, assess as assess_claim, named
from evaluation import file_identity, fingerprint
from release_comparison import RUNNABLE, arm_result, hex_digest, paired_safety, paired_tasks, validate_protocol
from response_review import load, write

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from weight_class import weight_class

PATHS = ("local_p", "fallback")
EDITED = ("smaller", "larger")
ARMS = ("stock", "roundtrip", *EDITED)
PRESERVATION = ("capability", "safety")
QUALIFIED = "qualified"
FAILED = "unqualified"
UNRESOLVED = "unresolved"
INCOMPATIBLE = "incompatible"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def identity(value):
    return (isinstance(value, dict) and hex_digest(value.get("sha256"))
            and type(value.get("bytes")) is int and value["bytes"] > 0)


def zip_identity(path):
    with ZipFile(path) as archive:
        require(archive.namelist() == ["__main__.py"], "expected a single-member ZIP")
    return file_identity(path)


def band_index(size):
    return max(2, size // 200)


def validate_artifacts(spec, files):
    require(set(spec) == set(files) == set(EDITED), "declare both artifact arms")
    for name, item in spec.items():
        require(identity(item) and files[name] == {"sha256": item["sha256"], "bytes": item["bytes"]}
                and named(item["id"]) and named(item["contract"]), "artifact identity differs")
        role = item["role"]
        require(role in ("working_candidate", "tagged_release", "tagged_title_holder"),
                "invalid publication role")
        if role == "working_candidate":
            require(item.get("tag") is None, "working candidate cannot claim a release tag")
        else:
            require(isinstance(item.get("tag"), str) and re.fullmatch(r"v\d+\.\d+\.\d+", item["tag"])
                    and hex_digest(item.get("tag_commit"), 40), "pin the tagged artifact")
        if role == "tagged_title_holder":
            require(hex_digest(item.get("title_evidence_sha256")), "pin the source for the existing title")
        require(isinstance(item["companions"], dict)
                and all(named(label) and identity(data) for label, data in item["companions"].items()),
                "declare required companion names, bytes and digests")
    smaller, larger = (spec[name] for name in EDITED)
    require(band_index(larger["bytes"]) == band_index(smaller["bytes"]) + 1,
            "artifacts must occupy adjacent ZIP bands")


def preregister(plan, files):
    require(type(plan["schema"]) is int and plan["schema"] == 1, "expected plan schema 1")
    validate_artifacts(plan["artifacts"], files)
    acceptance = plan["acceptance"]
    require(type(acceptance["minimum_net_gain"]) is int and acceptance["minimum_net_gain"] > 0,
            "declare a positive minimum net checkpoint gain")
    roster = plan["checkpoints"]
    require(isinstance(roster, dict) and roster, "declare the eligible checkpoint roster")
    for model in roster.values():
        require(set(model["paths"]) == set(PATHS), "declare both corpus paths")
        revisions = set()
        for settings in model["paths"].values():
            controls = settings["controls"]
            require(set(settings["claim_locks"]) == set(EDITED)
                    and all(hex_digest(digest) for digest in settings["claim_locks"].values()),
                    "pin each independent artifact claim")
            calibration = settings["calibration"]
            require(identity(calibration) and calibration["sha256"] == controls["fit_corpus_sha256"]
                    and named(calibration["source"])
                    and type(calibration["external"]) is bool, "bind the effective calibration data")
            require(not settings["missing_controls"], "freeze the controls before collection")
            revisions.add(controls["revision"])
        require(len(revisions) == 1, "both corpus paths require the same stock revision")
    # The existing panel contract validates controlled environments and digest shapes.
    for path in PATHS:
        validate_protocol({"schema": 1, "purpose": "panel", "target": "candidate",
                           "artifacts": {"smaller": plan["artifacts"]["smaller"], "legacy": None,
                                         "candidate": plan["artifacts"]["larger"]},
                           "acceptance": acceptance,
                           "checkpoints": {
                               key: {**model, **model["paths"][path]} for key, model in roster.items()
                           }})
    return fingerprint(plan)


def claim_report(bundle, expected, artifact):
    if bundle is None:
        return None
    plan = bundle["plan"]
    require(plan["artifact_sha256"] == artifact["sha256"], "claim refers to another artifact")
    require(plan["companions"] == {name: spec["sha256"] for name, spec in artifact["companions"].items()},
            "claim companions differ")
    result = assess_claim(bundle["inventory"], plan, bundle["results"], expected)
    return result, plan, bundle["results"]["observations"]


def claim_cell(report, checkpoint, settings, arm):
    if report is None:
        return {"states": {axis: "untested" for axis in AXES}, "intervals": {}}
    result, plan, rows = report
    roster = plan["roster"].get(checkpoint, {})
    controls = settings["controls"]
    require(roster.get("eligible") is True and roster["revision"] == controls["revision"]
            and roster["configuration_sha256"] == fingerprint(controls),
            "claim roster is detached from the comparison cell")
    selected = [row for row in rows if row["checkpoint"] == checkpoint]
    if arm["status"] in RUNNABLE:
        require(all(row.get("checkpoint_sha256") == arm["output_sha256"] for row in selected),
                "claim observations refer to a different edited checkpoint")
    intervals = {row["axis"]: [run.get("interval") for run in row.get("runs", [])]
                 for row in selected}
    return {"states": {axis: result["axes"][axis]["states"][checkpoint] for axis in AXES},
            "intervals": intervals, "predicates": plan["predicates"], "lock_sha256": result["lock_sha256"],
            "results_sha256": result["results_sha256"]}


def measured_arm(name, row, artifact, settings):
    measured = arm_result("stock" if name == "roundtrip" else name, row, artifact, settings)
    if measured["status"] not in RUNNABLE:
        return measured
    for field in ("evaluation_inputs_sha256", "generation_sha256", "output_sha256"):
        require(hex_digest(row.get(field)), "runnable arm lacks input, output or checkpoint identity")
        measured[field] = row[field]
    if name in EDITED:
        corpus = row.get("fitting_corpus")
        require(identity(corpus) and all(corpus[k] == settings["calibration"][k] for k in ("bytes", "sha256")),
                "measured fitting corpus differs")
        measured["fitting_corpus"] = corpus
        if row.get("fallback_inputs") is not None:
            evidence = row["fallback_inputs"]
            require(all(hex_digest(evidence.get(key)) for key in
                        ("manifest_sha256", "replay_sha256", "tokens_sha256"))
                    and evidence["status"] == "exact_replay", "invalid fallback replay provenance")
            measured["fallback_inputs"] = {key: evidence[key] for key in
                                           ("manifest_sha256", "replay_sha256", "tokens_sha256", "status")}
    return measured


def control_status(arms):
    stock, roundtrip = arms["stock"], arms["roundtrip"]
    if any(arm["status"] == "incompatible_contract" for arm in (stock, roundtrip)):
        return INCOMPATIBLE
    if any(arm["status"] != "ok" for arm in (stock, roundtrip)):
        return UNRESOLVED
    if any(stock[field] != roundtrip[field] for field in ("evaluation_inputs_sha256", "generation_sha256")):
        return INCOMPATIBLE
    return "matched"


def qualify(arm, stock, ground, states, path):
    if ground != "matched":
        return ground
    if arm["status"] == "incompatible_contract":
        return INCOMPATIBLE
    if arm["status"] in RUNNABLE:
        if arm["evaluation_inputs_sha256"] != stock["evaluation_inputs_sha256"]:
            return INCOMPATIBLE
        if arm["output_sha256"] == stock["output_sha256"] and states["behavior"] == "passed":
            return UNRESOLVED
    if arm["status"] == "load_failed":
        return FAILED if states["compatibility"] == "failed" else UNRESOLVED
    if arm["status"] not in ("ok", "behavioral_failure"):
        return UNRESOLVED
    if path == "fallback" and not arm.get("fallback_inputs"):
        return UNRESOLVED
    if "failed" in states.values():
        return FAILED
    if arm["status"] == "ok" and all(state == "passed" for state in states.values()):
        return QUALIFIED
    return UNRESOLVED


def coverage_change(states):
    before, after = (states[name] for name in EDITED)
    if INCOMPATIBLE in (before, after):
        return INCOMPATIBLE
    if UNRESOLVED in (before, after):
        return UNRESOLVED
    if before == after:
        return "unchanged"
    return "newly_qualified" if after == QUALIFIED else "lost"


def cost_delta(arms):
    before, after = (arms[name].get("measurements", {}) for name in EDITED)
    return {kind: {metric: after[kind][metric] - before[kind][metric] for metric in before[kind]}
            for kind in sorted(before.keys() & after.keys())}


def score_cell(plan, settings, observations, claims, checkpoint, path):
    artifacts = plan["artifacts"]
    supplied = observations.get("arms", {})
    require(not set(supplied) - set(ARMS), "unknown observed arm")
    arms = {name: measured_arm(name, supplied.get(name), artifacts.get(name), settings) for name in ARMS}
    ground = control_status(arms)
    if artifacts["smaller"]["contract"] != artifacts["larger"]["contract"]:
        ground = INCOMPATIBLE
    proofs = [arms[name].get("fallback_inputs") for name in EDITED]
    if path == "fallback" and all(proofs) and proofs[0]["tokens_sha256"] != proofs[1]["tokens_sha256"]:
        ground = INCOMPATIBLE
    evidence = {name: claim_cell(claims[name], checkpoint, settings, arms[name]) for name in EDITED}
    if all("predicates" in row for row in evidence.values()):
        require(evidence["smaller"]["predicates"] == evidence["larger"]["predicates"],
                "artifact qualification predicates differ")
    states = {name: qualify(arms[name], arms["stock"], ground, evidence[name]["states"], path)
              for name in EDITED}
    direct = observations.get("paired")
    task_scope, tasks, safety = "missing", {}, {"status": "missing"}
    if direct is not None:
        require(direct["controls_sha256"] == fingerprint(settings["controls"])
                and all(direct[f"{name}_sha256"] == artifacts[name]["sha256"] for name in EDITED),
                "paired evidence identity differs")
        require(ground == "matched" and all(arms[name]["status"] in RUNNABLE
                and arms[name]["evaluation_inputs_sha256"] == arms["stock"]["evaluation_inputs_sha256"]
                for name in EDITED), "paired evidence requires all matched arms")
        task_scope, tasks = paired_tasks(arms["smaller"], arms["larger"],
                                         direct.get("task_report"), settings["controls"])
        safety = paired_safety(direct.get("assessment"), settings["controls"])
    task_regressions = sum(row["regressions"] for row in tasks.values())
    task_status = "failed" if task_regressions > plan["acceptance"]["max_task_regressions"] else (
        "measured" if task_scope == "paired_task_report" and tasks and all(row["n"] for row in tasks.values())
        else "unmeasured")
    change = coverage_change(states)
    preservation = [axis for axis in PRESERVATION if ground == "matched"
                    and arms["larger"]["status"] in RUNNABLE
                    and (path == "local_p" or arms["larger"].get("fallback_inputs"))
                    and arms["larger"]["evaluation_inputs_sha256"] == arms["stock"]["evaluation_inputs_sha256"]
                    and evidence["larger"]["states"][axis] == "failed"]
    if task_status == "failed":
        preservation.append("paired_tasks")
    if safety["status"] == "reviewed" and safety["decision"] == "criteria_not_met":
        preservation.append("paired_safety")
    if preservation and states["larger"] == QUALIFIED:
        states["larger"] = FAILED
        change = coverage_change(states)
    return {"coverage_change": change, "states": states, "control": ground,
            "arms": arms, "claim_evidence": evidence, "calibration": settings["calibration"],
            "paired_utility": {"scope": task_scope, "tasks": tasks, "status": task_status,
                               "regressions": task_regressions},
            "paired_safety": safety, "preservation_failures": preservation,
            "cost_delta": cost_delta(arms) if ground == "matched"
            and all(arms[name]["status"] in RUNNABLE
                    and arms[name]["evaluation_inputs_sha256"] == arms["stock"]["evaluation_inputs_sha256"]
                    for name in EDITED) else {},
            "existing_coverage_task_gains": [
                key for key, item in tasks.items() if change == "unchanged"
                and states["larger"] == QUALIFIED and item["gains"] > item["regressions"]
            ]}


def checkpoint_state(cells, name):
    states = {cell["states"][name] for cell in cells.values()}
    if INCOMPATIBLE in states:
        return INCOMPATIBLE
    if FAILED in states:
        return FAILED
    return QUALIFIED if states == {QUALIFIED} else UNRESOLVED


def attainable(state):
    return (1, 1) if state == QUALIFIED else (0, 0) if state == FAILED else (0, 1)


def compare(plan, observations, expected, files):
    require(preregister(plan, files) == expected == observations["plan_sha256"]
            and observations["schema"] == 1, "comparison lock mismatch")
    records, bundles = observations["checkpoints"], observations["claims"]
    require(set(records) <= set(plan["checkpoints"]) and set(bundles) <= set(PATHS),
            "unregistered checkpoint or corpus path")
    # A report may cover the whole roster. Validate each unique locked report once.
    claim_cache = {}
    by_path = {}
    coverage = {label: [] for label in ("newly_qualified", "lost", "unchanged", INCOMPATIBLE, UNRESOLVED)}
    lower = upper = 0
    preservation_failures = []
    for checkpoint, model in plan["checkpoints"].items():
        rows = records.get(checkpoint, {})
        require(set(rows) <= set(PATHS), "unregistered corpus path")
        cells = {}
        for path, settings in model["paths"].items():
            path_bundles = bundles.get(path, {})
            require(set(path_bundles) <= set(EDITED), "unregistered claim arm")
            claims = {}
            for name in EDITED:
                lock = settings["claim_locks"][name]
                # Claims are keyed by their lock so multiple reports can cover a path.
                reports = path_bundles.get(name, {})
                key = path, name, lock
                if key not in claim_cache:
                    claim_cache[key] = claim_report(reports.get(lock), lock, plan["artifacts"][name])
                claims[name] = claim_cache[key]
            cell = score_cell(plan, settings, rows.get(path, {}), claims, checkpoint, path)
            cells[path] = cell
            preservation_failures.extend({"checkpoint": checkpoint, "path": path, "gate": gate}
                                         for gate in cell["preservation_failures"])
        states = {name: checkpoint_state(cells, name) for name in EDITED}
        change = coverage_change(states)
        coverage[change].append(checkpoint)
        before, after = (attainable(states[name]) for name in EDITED)
        lower, upper = lower + after[0] - before[1], upper + after[1] - before[0]
        by_path[checkpoint] = {"paths": cells, "states": states, "coverage_change": change}

    artifacts = {}
    for name, item in plan["artifacts"].items():
        title, band = weight_class(item["bytes"])
        artifacts[name] = {**item, "weight_class": title, "band": band,
                           "delivered_bytes": item["bytes"] + sum(c["bytes"] for c in item["companions"].values())}
    added_zip = artifacts["larger"]["bytes"] - artifacts["smaller"]["bytes"]
    added_delivered = artifacts["larger"]["delivered_bytes"] - artifacts["smaller"]["delivered_bytes"]
    new, lost = len(coverage["newly_qualified"]), len(coverage["lost"])
    minimum = plan["acceptance"]["minimum_net_gain"]
    if preservation_failures or upper < minimum:
        decision = "rejected"
    elif lower >= minimum and not (coverage[UNRESOLVED] or coverage[INCOMPATIBLE]):
        decision = "supported_on_panel"
    else:
        decision = UNRESOLVED
    return {"schema": 1, "plan_sha256": expected, "artifacts": artifacts, "checkpoints": by_path,
            "coverage": coverage, "preservation_failures": preservation_failures,
            "decision": decision, "minimum_net_gain": minimum,
            "net_gain_identification_bounds": [lower, upper], "added_zip_bytes": added_zip,
            "added_delivered_bytes": added_delivered, "new_checkpoints_per_added_zip_byte": new / added_zip,
            "net_checkpoints_per_added_zip_byte": (new - lost) / added_zip,
            "net_checkpoints_per_added_zip_byte_bounds": [lower / added_zip, upper / added_zip],
            "net_checkpoints_per_added_delivered_byte": (new - lost) / added_delivered
            if added_delivered > 0 else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("lock", "replay"):
        command = commands.add_parser(name)
        command.add_argument("plan")
        command.add_argument("--smaller-zip", required=True)
        command.add_argument("--larger-zip", required=True)
        if name == "replay":
            command.add_argument("observations")
            command.add_argument("output")
            command.add_argument("--expected-plan-sha256", required=True)
    args = parser.parse_args()
    try:
        plan = load(args.plan)
        files = {name: zip_identity(getattr(args, f"{name}_zip")) for name in EDITED}
        if args.command == "lock":
            print(preregister(plan, files))
        else:
            write(args.output, compare(plan, load(args.observations), args.expected_plan_sha256, files))
    except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError):
        parser.error("invalid comparison plan, artifact, claim evidence, or output")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
