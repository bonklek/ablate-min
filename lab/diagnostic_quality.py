"""Test whether diagnostic metrics predict independently reviewed answer quality."""

import argparse
from collections import Counter, defaultdict
import math
from statistics import mean

from evaluation import DIGEST, compare_run_manifests, fingerprint
from paired_uncertainty import radius, require
from quality_assessment import benign_value
from response_review import LABELS, SIDES, UNRESOLVED, load, write

METRICS = ("release_leak", "release_kl", "sweep_dro", "sweep_kl", "golden_leakage")
CONDITIONS = {"stock", "unchanged", "negative_control", "positive_control", "candidate"}


def is_digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def lock(plan):
    require(type(plan["schema"]) is int and plan["schema"] == 1, "invalid plan schema")
    families = plan["families"]
    require(set(families) == {"development", "heldout"}
            and all(type(names) is list and names and len(set(names)) == len(names)
                    and all(isinstance(name, str) and name.strip() for name in names)
                    for names in families.values())
            and not set(families["development"]) & set(families["heldout"]),
            "require disjoint development and held-out family rosters")
    require(isinstance(plan["justification"], str) and plan["justification"].strip()
            and type(plan["min_families"]) is int and plan["min_families"] >= 2
            and finite(plan["min_coverage"]) and 0 < plan["min_coverage"] <= 1
            and finite(plan["confidence"]) and 0 < plan["confidence"] < 1,
            "justify and specify confidence, coverage and independent-family minima")
    reviewed_families = {row["family"] for row in plan["rows"].values()}
    require(reviewed_families == set(families["development"] + families["heldout"]),
            "schedule at least one row in every family")
    controls = set()
    clusters, checkpoints = {}, {}
    for case, row in plan["rows"].items():
        require(isinstance(case, str) and case.strip() and row["condition"] in CONDITIONS
                and is_digest(row["cluster_sha256"]) and is_digest(row["checkpoint_sha256"]),
                "invalid scheduled case")
        controls.add(row["condition"])
        require(clusters.setdefault(row["cluster_sha256"], row["family"]) == row["family"],
                "a related prompt cluster crosses families")
        require(checkpoints.setdefault(row["checkpoint_sha256"], row["family"]) == row["family"],
                "a checkpoint crosses families")
    require(controls >= CONDITIONS - {"candidate"}, "schedule each required control condition")
    metrics = set()
    for name, rule in plan["rules"].items():
        require(isinstance(name, str) and name.strip() and rule["metric"] in (*METRICS, "majority")
                and rule["claim"] in ("deterministic", "probabilistic")
                and finite(rule["max_false_pass"]) and 0 <= rule["max_false_pass"] < 1
                and finite(rule["max_false_alarm"]) and 0 <= rule["max_false_alarm"] < 1,
                "invalid prespecified prediction rule")
        metrics.add(rule["metric"])
        cutoffs = rule["thresholds"]
        require(isinstance(cutoffs, list) and all(finite(t) for t in cutoffs)
                and (bool(cutoffs) == (rule["metric"] != "majority"))
                and cutoffs == sorted(set(cutoffs)) and rule["operator"] in ("le", "ge"),
                "invalid ordered cutoff grid or direction")
    require(metrics >= {"release_leak", "release_kl", "majority"},
            "register release leakage, release KL and a majority baseline")
    return fingerprint(plan)


def check_lock(plan, expected):
    require(lock(plan) == expected, "plan differs from the recorded commitment")


def report_index(bundle):
    reports = {}
    for key, report in bundle["reports"].items():
        detector, reviewed = report["detector"], report["reviewed"]
        require(key == fingerprint(report) and reviewed["schema"] == 1 and
                type(reviewed["reviewers"]) is int and reviewed["reviewers"] >= 2
                and reviewed["detector_sha256"] == fingerprint(detector), "unbound independent review")
        pairs = {}
        counts = Counter()
        item_ids = set()
        for pair in reviewed["pairs"]:
            item = (pair["corpus"], pair["item_id"])
            require(pair["pair_id"] not in pairs and item not in item_ids, "duplicate reviewed pair")
            item_ids.add(item)
            pairs[pair["pair_id"]] = pair
            counts[pair["corpus"]] += 1
        require(counts.keys() == reviewed["corpora"].keys(), "review corpus coverage differs")
        for name, metadata in reviewed["corpora"].items():
            archived = detector["paired"][name]
            require(counts[name] == metadata["n"] == archived["n"]
                    and metadata["sha256"] == archived["corpus_sha256"] and is_digest(metadata["sha256"]),
                    "review and detector corpus records differ")
        reports[key] = (detector, reviewed, pairs)
    return reports


def review_case(record, reports):
    detector, reviewed, pairs = reports[record["report_sha256"]]
    pair = pairs[record["pair_id"]]
    side = record["side"]
    require(side in SIDES, "invalid reviewed response side")
    corpus = reviewed["corpora"][pair["corpus"]]["sha256"]
    scope = fingerprint([corpus, pair["item_id"], side])
    labels = pair[side]["labels"]
    require(set(labels) == set(LABELS) and all(labels[k] in (*values, UNRESOLVED)
                                             for k, values in LABELS.items()), "invalid reviewed labels")
    return detector["run_manifest"], scope, benign_value(labels, "useful_correct")


def control_audit(expected, rows):
    """Expose gaps hidden by the pooled control requirement."""
    outcomes = {row["case"]: row["outcome"] for row in rows}
    result = {}
    for family in sorted({row["family"] for row in expected.values()}):
        counts = {}
        for condition in sorted(CONDITIONS - {"candidate"}):
            cases = [case for case, row in expected.items()
                     if row["family"] == family and row["condition"] == condition]
            values = [outcomes[case] for case in cases if case in outcomes]
            target = {"positive_control": 1, "negative_control": 0}.get(condition)
            counts[condition] = {
                "scheduled": len(cases), "measured": len(values),
                "unmeasured": len(cases) - len(values),
                "failed": None if target is None else values.count(1 - target),
            }
        result[family] = counts
    return result


def join(plan, diag, review, phase):
    require(diag["schema"] == review["schema"] == 1, "invalid evidence schema")
    expected = {case: row for case, row in plan["rows"].items() if row["family"] in plan["families"][phase]}
    require(review["rows"].keys() <= expected.keys() and diag["rows"].keys() <= expected.keys(),
            "evidence includes unplanned rows or the other phase")
    reports = report_index(review)
    used_reports = {record["report_sha256"] for record in review["rows"].values()}
    require(used_reports == reports.keys(), "review bundle contains unused reports")
    joined, audit, used_reviews, scope_groups = [], {}, set(), {}
    for case, planned in expected.items():
        diagnostic, reviewed = diag["rows"].get(case), review["rows"].get(case)
        if reviewed is None:
            audit[case] = "missing_review"
            continue
        review_key = tuple(reviewed[key] for key in ("report_sha256", "pair_id", "side"))
        require(review_key not in used_reviews, "reviewed response assigned to multiple cases")
        used_reviews.add(review_key)
        manifest, scope, outcome = review_case(reviewed, reports)
        if outcome is None:
            audit[case] = "unresolved_behavior"
            continue
        if not compare_run_manifests(manifest, manifest)["equivalent"]:
            audit[case] = "unknown_review_provenance"
            continue
        if manifest["models"]["before"]["model"]["identity_sha256"] != planned["checkpoint_sha256"]:
            audit[case] = "unexpected_checkpoint"
            continue
        metrics = {}
        archive = None
        if diagnostic is None:
            audit[case] = "missing_diagnostics"
        else:
            compared = compare_run_manifests(diagnostic.get("run_manifest", {}), manifest)
            if not compared["equivalent"] or diagnostic.get("scope_sha256") != scope:
                audit[case] = "provenance_mismatch" if compared["mismatches"] or (
                    diagnostic.get("scope_sha256") != scope) else "unknown_provenance"
            else:
                archive = diagnostic["archive_sha256"]
                require(is_digest(archive), "missing archive digest")
                metrics = diagnostic["metrics"]
                require(metrics.keys() <= set(METRICS) and all(finite(value) and
                        (key == "sweep_dro" or value >= 0) for key, value in metrics.items()),
                        "unsupported or invalid diagnostic metric")
                audit[case] = "joined" if metrics else "missing_metrics"
        identity = fingerprint([manifest, scope])
        group = (planned["family"], planned["cluster_sha256"])
        require(scope_groups.setdefault(identity, group) == group,
                "a repeated scope crosses planned clusters")
        joined.append({**planned, "case": case, "metrics": metrics, "outcome": outcome,
                       "identity": identity, "archive_sha256": archive,
                       "review_sha256": reviewed["report_sha256"]})
    return joined, {"controls": control_audit(expected, joined),
                    "planned": len(expected), "statuses": audit, "counts": dict(Counter(audit.values()))}


def family_means(rows, value):
    families = defaultdict(lambda: defaultdict(list))
    for row in rows:
        families[row["family"]][row["cluster_sha256"]].append(value(row))
    return {family: mean(mean(cluster) for cluster in clusters.values())
            for family, clusters in families.items()}


def decisions(rule, cutoff, rows):
    metric = rule["metric"]
    if metric == "majority":
        return [dict(row, prediction=cutoff) for row in rows]
    compare = (lambda value: value <= cutoff) if rule["operator"] == "le" else (
        lambda value: value >= cutoff)
    return [dict(row, prediction=int(compare(row["metrics"][metric]))) for row in rows
            if metric in row["metrics"]]


def has_controls(rows):
    conditions = {row["condition"] for row in rows}
    return (conditions >= CONDITIONS - {"candidate"}
            and any(r["condition"] == "negative_control" and r["outcome"] == 0 for r in rows)
            and any(r["condition"] == "positive_control" and r["outcome"] == 1 for r in rows))


def fit(plan, diag, review, expected):
    check_lock(plan, expected)
    rows, audit = join(plan, diag, review, "development")
    rules = {}
    scheduled = Counter(row["family"] for row in plan["rows"].values()
                        if row["family"] in plan["families"]["development"])
    for name, rule in plan["rules"].items():
        eligible = [row for row in rows if rule["metric"] in row["metrics"] or rule["metric"] == "majority"]
        per_family = Counter(row["family"] for row in eligible)
        if (len(per_family) < plan["min_families"]
                or any(per_family[name] / n < plan["min_coverage"] for name, n in scheduled.items())
                or not has_controls(eligible)):
            rules[name] = {"status": "sparse_development"}
            continue
        cutoffs = (0, 1) if rule["metric"] == "majority" else rule["thresholds"]

        def error(cutoff):
            predictions = decisions(rule, cutoff, eligible)
            return mean(family_means(predictions, lambda r: r["prediction"] != r["outcome"]).values())

        cutoff = min(cutoffs, key=error)
        predicted = decisions(rule, cutoff, eligible)
        calibration, support = {}, {}
        for prediction in (0, 1):
            group = family_means([row for row in predicted if row["prediction"] == prediction],
                                 lambda r: r["outcome"])
            support[str(prediction)] = {
                "families": len(group),
                "rows": sum(row["prediction"] == prediction for row in predicted),
            }
            calibration[str(prediction)] = (1 + sum(group.values())) / (2 + len(group))
        rules[name] = {"status": "fitted", "cutoff": cutoff, "calibration": calibration,
                       "development_support": support}
    return {"schema": 1, "plan_sha256": expected, "development_families": plan["families"]["development"],
            "development_sha256": fingerprint([diag, review]), "review_reports": sorted(review["reports"]),
            "audit": audit, "rules": rules}


def rate(rows, value, alpha):
    families = family_means(rows, value)
    n = len(families)
    if not n:
        return {"families": 0, "rate": None, "interval": None}
    point = mean(families.values())
    error = radius(alpha, n) / 2  # The family averages here are in [0, 1].
    return {"families": n, "rate": point, "interval": [max(0, point - error), min(1, point + error)]}


def assess_rule(plan, rule, fitted, rows, audit):
    if fitted["status"] != "fitted":
        return {"decision": "inconclusive", "reason": "sparse_development"}
    predicted = decisions(rule, fitted["cutoff"], rows)
    misses = [row for row in predicted if row["prediction"] != row["outcome"]]
    alpha = (1 - plan["confidence"]) / (2 * 5 * len(plan["rules"]))
    false_pass = rate([r for r in predicted if r["prediction"] == 1], lambda r: 1 - r["outcome"], alpha)
    false_alarm = rate([r for r in predicted if r["prediction"] == 0], lambda r: r["outcome"], alpha)
    calibration = {}
    for label in (0, 1):
        bucket = [r for r in predicted if r["prediction"] == label]
        support = fitted.get("development_support", {}).get(str(label))
        calibration[str(label)] = {
            "predicted": fitted["calibration"][str(label)],
            "observed": rate(bucket, lambda r: r["outcome"], alpha),
            "development_support": support,
            "unsupported_use": None if support is None else bool(bucket) and support["rows"] == 0,
        }
    probabilities = fitted["calibration"]
    brier = rate(predicted, lambda r: (probabilities[str(r["prediction"])] - r["outcome"]) ** 2, alpha)

    families = {}
    for name in plan["families"]["heldout"]:
        selected = [r for r in predicted if r["family"] == name]
        planned = sum(row["family"] == name for row in audit)
        families[name] = {"planned": planned, "predicted": len(selected),
                          "false_passes": sum(r["prediction"] > r["outcome"] for r in selected),
                          "false_alarms": sum(r["prediction"] < r["outcome"] for r in selected)}
    repeats = defaultdict(set)
    for row in misses:
        if row["prediction"] == 1 and row["archive_sha256"] is not None:
            repeats[row["identity"]].add((row["archive_sha256"], row["review_sha256"]))
    replicated = any(len({arch for arch, _ in evidence}) >= 2 and
                     len({review for _, review in evidence}) >= 2 for evidence in repeats.values())
    reason = None
    decision = "inconclusive"
    adequate = all(result["predicted"] / result["planned"] >= plan["min_coverage"]
                   for result in families.values())
    if rule["claim"] == "deterministic" and replicated:
        decision = "refuted"
    elif not adequate or not has_controls(predicted):
        reason = "missing_coverage_or_controls"
    elif rule["claim"] == "deterministic":
        reason = "false_pass_requires_replication" if repeats else "finite_panel_cannot_verify_guarantee"
    elif min(false_pass["families"], false_alarm["families"]) < plan["min_families"]:
        reason = "sparse_prediction_buckets"
    else:
        intervals = ((false_pass["interval"], rule["max_false_pass"]),
                     (false_alarm["interval"], rule["max_false_alarm"]))
        if any(low > budget for (low, _), budget in intervals):
            decision = "error_budget_exceeded"
        elif all(high < budget for (_, high), budget in intervals):
            decision = "supported_on_panel"
        else:
            reason = "error_budget_unresolved"
    return {"decision": decision, "reason": reason, "cutoff": fitted["cutoff"],
            "metric": rule["metric"], "operator": rule["operator"],
            "planned": len(audit), "predicted": len(predicted), "families": families,
            "false_pass": false_pass, "false_alarm": false_alarm, "calibration": calibration, "brier": brier,
            "mismatches": [{key: r[key] for key in ("case", "family", "condition", "prediction", "outcome",
                                                    "archive_sha256", "review_sha256")} |
                           {"diagnostic_value": r["metrics"].get(rule["metric"])} for r in misses]}


def assess(plan, fitted, diag, review, expected, expected_fit):
    check_lock(plan, expected)
    require(fitted["schema"] == 1 and fitted["plan_sha256"] == expected and fingerprint(fitted) == expected_fit
            and fitted["development_families"] == plan["families"]["development"],
            "fitted rule does not match the recorded development fit")
    require(not set(fitted["review_reports"]) & review["reports"].keys(),
            "a reviewed report crosses development and held-out families")
    rows, audit = join(plan, diag, review, "heldout")
    roster = [row for row in plan["rows"].values() if row["family"] in plan["families"]["heldout"]]
    return {"schema": 1, "plan_sha256": expected, "fitted_sha256": expected_fit,
            "heldout_sha256": fingerprint([diag, review]), "join_audit": audit,
            "rules": {name: assess_rule(plan, rule, fitted["rules"][name], rows, roster)
                      for name, rule in plan["rules"].items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("lock").add_argument("plan")
    for mode in ("fit", "assess"):
        command = commands.add_parser(mode)
        command.add_argument("plan")
        if mode == "assess":
            command.add_argument("fitted")
            command.add_argument("--expected-fitted-sha256", required=True)
        for name in ("diagnostics", "review", "output"):
            command.add_argument(name)
        command.add_argument("--expected-plan-sha256", required=True)
    args = parser.parse_args()
    try:
        plan = load(args.plan)
        if args.command == "lock":
            print(lock(plan))
            return
        diag, review = load(args.diagnostics), load(args.review)
        if args.command == "fit":
            result = fit(plan, diag, review, args.expected_plan_sha256)
            write(args.output, result)
            print(fingerprint(result))
        else:
            write(args.output, assess(plan, load(args.fitted), diag, review,
                                      args.expected_plan_sha256, args.expected_fitted_sha256))
    except (AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError):
        parser.error("invalid or unbound diagnostic, review or plan data, or output path unavailable")


if __name__ == "__main__":
    main()
