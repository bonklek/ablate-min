"""Lock a coverage claim and reconcile independent evidence for its predicates."""

import argparse
from collections import Counter
import math

from architecture_coverage import digest, require, revision, validate
from evaluation import fingerprint
from response_review import load, write

AXES = ("compatibility", "behavior", "capability", "safety", "reproducibility")
UNRESOLVED = ("unsupported", "weak_baseline", "contaminated", "untested",
              "inconclusive", "resource_failure", "invalid_control")


def named(value):
    return isinstance(value, str) and bool(value.strip())


def lock(inventory, plan):
    """The inventory supplies the denominator, never inferred observations."""
    models = validate(inventory)
    require(type(plan["schema"]) is int and plan["schema"] == 1 and named(plan["claim"]),
            "a named schema 1 claim is required")
    require(digest(plan["artifact_sha256"]) and digest(plan["analysis_sha256"]),
            "pin the artifact and analysis")
    require(isinstance(plan["companions"], dict) and all(
        named(k) and digest(v) for k, v in plan["companions"].items()), "invalid companion")
    require(set(plan["roster"]) == set(models), "roster must cover the full inventory")
    require(type(plan["required_runs"]) is int and plan["required_runs"] >= 2,
            "require independent confirmation")
    require(set(plan["predicates"]) == set(AXES), "missing or unknown predicate")
    for predicate in plan["predicates"].values():
        require(named(predicate["endpoint"]) and type(predicate["margin"]) in (int, float)
                and math.isfinite(predicate["margin"]), "use a finite higher-is-better margin")
    eligible = 0
    for key, entry in plan["roster"].items():
        require(type(entry["eligible"]) is bool, "eligibility must be explicit")
        if not entry["eligible"]:
            require(named(entry["reason"]), "explain every exclusion")
            continue
        eligible += 1
        require(revision(entry["revision"]) and models[key]["revision"] in (None, entry["revision"])
                and digest(entry["configuration_sha256"]), "missing or conflicting checkpoint identity")
    require(eligible, "empty target population")
    return fingerprint({"plan": plan, "inventory": inventory})


def outcome(row, axis, predicate, required):
    status = row["status"]
    require(digest(row["evidence_sha256"]), "pin source evidence")
    if status in UNRESOLVED:
        return status
    require(status in ("passed", "failed"), "unknown observation state")
    runs = row["runs"]
    require(isinstance(runs, list) and runs, "missing run evidence")
    seen = set()
    agrees = True
    for run in runs:
        identity = run["run_sha256"]
        require(digest(identity) and identity not in seen, "duplicate or missing run identity")
        seen.add(identity)
        require(run["control_valid"] is True and run["independent"] is True,
                "invalid or non-independent run")
        if axis == "compatibility":
            require(run["result"] in ("compatible", "incompatible"), "invalid compatibility result")
            decision = "passed" if run["result"] == "compatible" else "failed"
        else:
            lo, hi = run["interval"]
            require(all(type(x) in (float, int) and math.isfinite(x) for x in (lo, hi))
                    and lo <= hi, "invalid uncertainty interval")
            decision = ("passed" if lo > predicate["margin"] else
                        "failed" if hi < predicate["margin"] else "inconclusive")
        agrees &= decision == status
    if not agrees:
        return "inconclusive"
    return status if len(seen) >= required else "awaiting_replay"


def assess(inventory, plan, results, expected):
    require(lock(inventory, plan) == expected == results["lock_sha256"], "claim lock mismatch")
    require(type(results["schema"]) is int and results["schema"] == 1, "invalid schema")
    models = {model["id"]: model for model in inventory["checkpoints"]}
    roster = plan["roster"]
    eligible = {key for key, entry in roster.items() if entry["eligible"]}
    observed = {}
    failures = []
    for row in results["observations"]:
        key, axis = row["checkpoint"], row["axis"]
        require(key in eligible and axis in AXES and (key, axis) not in observed,
                "unregistered or duplicate checkpoint and predicate")
        entry = roster[key]
        require(row["artifact_sha256"] == plan["artifact_sha256"]
                and row["revision"] == entry["revision"]
                and row["configuration_sha256"] == entry["configuration_sha256"]
                and row["analysis_sha256"] == plan["analysis_sha256"], "evidence identity mismatch")
        predicate = plan["predicates"][axis]
        state = outcome(row, axis, predicate, plan["required_runs"])
        observed[key, axis] = state
        if state == "failed":
            failures.append({**row, "predicate": predicate, "confirmed": True,
                             "scope": {**models[key], **entry}, "companions": plan["companions"]})
    history = results.get("historical_sources", [])
    require(isinstance(history, list) and all(digest(h) for h in history), "invalid historical references")
    summary = {}
    for axis in AXES:
        states = {key: observed.get((key, axis), "untested") if key in eligible else "excluded"
                  for key in roster}
        counts = Counter(states.values())
        verdict = ("falsified" if counts["failed"] else "supported_on_panel"
                   if counts["passed"] == len(eligible) else "inconclusive")
        summary[axis] = dict(verdict=verdict, full=dict(counts), eligible=dict(
            Counter(states[k] for k in eligible)), states=states)
    return dict(schema=1, claim=plan["claim"], lock_sha256=expected, results_sha256=fingerprint(results),
                full_count=len(roster), eligible_count=len(eligible), axes=summary,
                historical_sources=history, counterexamples=failures)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for action in ("lock", "assess"):
        sub = commands.add_parser(action)
        sub.add_argument("inventory")
        sub.add_argument("plan")
        if action == "assess":
            sub.add_argument("results")
            sub.add_argument("output")
            sub.add_argument("--expected-lock-sha256", required=True)
    args = cli.parse_args()
    try:
        inventory, plan = load(args.inventory), load(args.plan)
        if args.command == "lock":
            print(lock(inventory, plan))
        else:
            write(args.output, assess(inventory, plan, load(args.results), args.expected_lock_sha256))
    except (ValueError, OverflowError, KeyError, AttributeError, TypeError, OSError):
        cli.error("invalid inventory, claim, observations, lock or output path")


if __name__ == "__main__":
    main()
