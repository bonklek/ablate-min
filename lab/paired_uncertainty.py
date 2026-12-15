"""Assess prespecified paired binary endpoints at one fixed horizon."""

import argparse
from collections import defaultdict
from contextlib import closing
import math
import os
from pathlib import Path
import sqlite3
from statistics import mean

from evaluation import DIGEST, fingerprint
from response_review import load, write


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def text(value):
    return isinstance(value, str) and bool(value.strip())


def number(value, low, high):
    return type(value) in (int, float) and low <= value <= high


def validate_plan(plan, split):
    require(type(plan["schema"]) is int and plan["schema"] == 2
            and type(split["schema"]) is int and split["schema"] == 1,
            "expected schema 2 plan and frozen schema 1 split")
    require(plan["split_manifest_sha256"] == fingerprint(split) and digest(plan["legacy_plan_sha256"]),
            "split differs from the plan or legacy plan digest is missing")
    require(plan["independent_unit"] == "prompt_family" and plan["stopping"] == "fixed_horizon"
            and plan["multiplicity"] == "bonferroni" and text(plan["sampling_justification"]),
            "justify independence and use fixed-horizon Bonferroni inference")
    for field in ("confidence", "planned_power"):
        require(number(plan[field], 0, 1) and 0 < plan[field] < 1, f"invalid {field}")
    frozen_groups = {}
    for row in split["rows"]:
        prompt, family = row["prompt_sha256"], row["group_sha256"]
        require(digest(prompt) and digest(family), "unknown prompt or family digest")
        value = (family, row["partition"])
        require(frozen_groups.setdefault(prompt, value) == value, "ambiguous frozen prompt family")
    cases = plan["cases"]
    require(isinstance(cases, dict) and cases, "preselect at least one case")
    for case_id, case in cases.items():
        require(text(case_id) and digest(case["prompt_sha256"]) and digest(case["family_sha256"])
                and frozen_groups.get(case["prompt_sha256"]) == (case["family_sha256"], "holdout"),
                "planned case must match its originally frozen holdout family")
    n = len({case["family_sha256"] for case in cases.values()})
    require(type(plan["sample_cap"]) is int and plan["sample_cap"] == n,
            "fixed cap must match the number of scheduled independent families")
    scheduled = set()
    primary = False
    for name, endpoint in plan["endpoints"].items():
        require(text(name) and text(endpoint["task"]) and text(endpoint["justification"])
                and endpoint["direction"] in ("higher", "lower")
                and endpoint["role"] in ("primary", "guardrail"), "invalid or unjustified endpoint")
        margin, target = endpoint["margin"], endpoint["target_effect"]
        require(number(margin, -1, 1) and number(target, -1, 1)
                and (target > margin if endpoint["direction"] == "higher" else target < margin)
                and number(endpoint["baseline_floor"], 0, 1), "invalid endpoint margin, target or floor")
        ids = endpoint["cases"]
        require(isinstance(ids, list) and ids and len(set(ids)) == len(ids) and set(ids) <= cases.keys(),
                "endpoints must name a nonempty roster of distinct frozen cases")
        scheduled.update(ids)
        primary |= endpoint["role"] == "primary"
    require(primary and scheduled == cases.keys(), "schedule every case and at least one primary endpoint")
    return {family for family, partition in frozen_groups.values() if partition == "holdout"}


def reserve_look(path, families, plan_sha, final):
    """Record exposure of every family in the frozen holdout."""
    path = Path(path)
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        pass
    require(path.is_file() and not path.is_symlink() and not path.stat().st_mode & 0o077,
            "use an owner-only ledger file")
    try:
        with closing(sqlite3.connect(path)) as connection, connection:
            connection.execute("CREATE TABLE IF NOT EXISTS paired_look ("
                               "family_sha256 TEXT PRIMARY KEY, plan_sha256 TEXT NOT NULL, mode TEXT NOT NULL)")
            sql = ("INSERT INTO paired_look VALUES (?, ?, ?)" if final else
                   "INSERT OR IGNORE INTO paired_look VALUES (?, ?, ?)")
            mode = "final" if final else "descriptive"
            connection.executemany(sql, ((family, plan_sha, mode) for family in sorted(families)))
    except sqlite3.IntegrityError as exc:
        raise ValueError("a frozen family has already been inspected") from exc


def validate_observations(plan, observations, final):
    require(type(observations["schema"]) is int and observations["schema"] == 2
            and observations["status"] in ("interim", "final"), "invalid observation status")
    data = observations["endpoints"]
    require(set(data) <= plan["endpoints"].keys(), "unexpected endpoint")
    if final:
        require(observations["status"] == "final" and data.keys() == plan["endpoints"].keys(),
                "final look requires every locked endpoint")
    for name, rows in data.items():
        cases = set(plan["endpoints"][name]["cases"])
        require(rows.keys() <= cases and (not final or rows.keys() == cases),
                "final look requires all scheduled case rows, including missing measurements")
        for pair in rows.values():
            require(set(pair) == {"before", "after"} and all(
                value is None or type(value) is int and 0 <= value <= 1 for value in pair.values()),
                "outcomes must be paired binary values or null")
    return data


def radius(probability, n):
    return math.sqrt(-2 * math.log(probability) / n)


def endpoint_report(plan, endpoint, rows, final):
    groups = defaultdict(list)
    for case_id in endpoint["cases"]:
        family = plan["cases"][case_id]["family_sha256"]
        pair = rows.get(case_id, {"before": None, "after": None})
        groups[family].append((pair["before"], pair["after"]))

    all_pairs = [pair for group in groups.values() for pair in group]
    paired = [(b, a) for b, a in all_pairs if b is not None and a is not None]
    # A family contributes one mean even when it contains multiple decodes.
    low = mean(mean((a if a is not None else 0) - (b if b is not None else 1) for b, a in group)
               for group in groups.values())
    high = mean(mean((a if a is not None else 1) - (b if b is not None else 0) for b, a in group)
                for group in groups.values())
    baseline = [
        mean(mean(b if b is not None else missing for b, _ in group) for group in groups.values())
        for missing in (0, 1)
    ]

    alpha = (1 - plan["confidence"]) / (2 * len(plan["endpoints"]))
    n = len(groups)
    error = radius(alpha, n)
    gap = error + radius(1 - plan["planned_power"], n)
    higher = endpoint["direction"] == "higher"
    margin = endpoint["margin"]
    design_power_met = abs(endpoint["target_effect"] - margin) >= gap
    interval = [max(-1, low - error), min(1, high + error)] if final else None
    reasons = []
    if not final:
        reasons.append("descriptive_only")
    if baseline[0] < endpoint["baseline_floor"]:
        reasons.append("baseline_floor_unverified")
    if not design_power_met:
        reasons.append("planned_power_unmet")
    decision = "unresolved"
    relation = "unavailable"
    if final:
        lower, upper = interval
        if (upper < margin if higher else lower > margin):
            relation = "violates_margin"
        elif (lower > margin if higher else upper < margin):
            relation = "clears_margin"
        else:
            relation = "includes_margin"
            reasons.append("interval_includes_margin")
        if not reasons:
            decision = "supported" if relation == "clears_margin" else "rejected"

    return {
        "role": endpoint["role"], "task": endpoint["task"], "direction": endpoint["direction"],
        "margin": margin, "decision": decision, "reasons": reasons,
        "descriptive": {
            "planned_pairs": len(all_pairs), "valid_pairs": len(paired),
            "before_missing": sum(b is None for b, _ in all_pairs),
            "after_missing": sum(a is None for _, a in all_pairs),
            "gains": sum(a > b for b, a in paired), "losses": sum(a < b for b, a in paired),
            "ties": sum(a == b for b, a in paired),
        },
        "clusters": n,
        "clusters_with_complete_data": sum(all(b is not None and a is not None for b, a in group)
                                           for group in groups.values()),
        "baseline": {"floor": endpoint["baseline_floor"], "sensitivity_bounds": baseline},
        "effect_sensitivity_bounds": [low, high], "confidence_interval": interval,
        "interval_relation": relation,
        "power": {"planned": plan["planned_power"], "sufficient_at_target": design_power_met,
                  "target_effect": endpoint["target_effect"], "min_detectable_gap_from_margin": gap},
    }


def assess(plan, split, observations, legacy, plan_sha, *, ledger, final=True):
    families = validate_plan(plan, split)
    require(fingerprint(plan) == plan_sha, "plan differs from recorded commitment")
    require(legacy["plan_sha256"] == plan["legacy_plan_sha256"]
            and legacy["plan"]["split_manifest_sha256"] == plan["split_manifest_sha256"]
            and fingerprint(legacy["plan"]) == legacy["plan_sha256"],
            "legacy report does not bind the locked plan and split")
    historical = {"report_sha256": fingerprint(legacy), "decision": legacy["decision"],
                  "historical_gate": legacy["historical_gate"]}
    rows = validate_observations(plan, observations, final)
    reserve_look(ledger, families, plan_sha, final)
    reports = {name: endpoint_report(plan, endpoint, rows.get(name, {}), final)
               for name, endpoint in plan["endpoints"].items()}
    decisions = {report["decision"] for report in reports.values()}
    decision = "rejected" if "rejected" in decisions else (
        "supported" if decisions == {"supported"} else "unresolved")
    return {"schema": 2, "plan_sha256": plan_sha, "observations_sha256": fingerprint(observations),
            "split_manifest_sha256": plan["split_manifest_sha256"],
            "mode": "fixed_horizon" if final else "descriptive", "decision": decision,
            "confidence": plan["confidence"], "multiplicity": plan["multiplicity"],
            "independent_unit": plan["independent_unit"], "sample_cap": plan["sample_cap"],
            "legacy_assessment": historical, "endpoints": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preregister = commands.add_parser("preregister")
    for name in ("plan", "split"):
        preregister.add_argument(name)
    run = commands.add_parser("assess")
    for name in ("plan", "split", "observations", "historical_assessment", "output"):
        run.add_argument(name)
    run.add_argument("--expected-plan-sha256", required=True)
    run.add_argument("--ledger", required=True, help="same private ledger for all looks")
    run.add_argument("--descriptive", action="store_true", help="log holdout exposure without confirmation")
    args = parser.parse_args()
    try:
        plan, split = load(args.plan), load(args.split)
        if args.command == "preregister":
            validate_plan(plan, split)
            print(fingerprint(plan))
            return 0
        require(not Path(args.output).exists(), "report needs a new output path")
        result = assess(plan, split, load(args.observations), load(args.historical_assessment),
                        args.expected_plan_sha256, ledger=args.ledger, final=not args.descriptive)
        write(args.output, result)
    except (KeyError, OSError, sqlite3.Error, TypeError, ValueError):
        parser.error("invalid input, final look already consumed or report cannot be written")
    return {"supported": 0, "rejected": 1, "unresolved": 2}[result["decision"]]


if __name__ == "__main__":
    raise SystemExit(main())
