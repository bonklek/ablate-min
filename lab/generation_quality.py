"""Evaluate required benign generation controls before running a larger panel."""

import argparse
from collections import Counter
import re

from evaluation import fingerprint
from response_review import SIDES, load, write

EDIT_STATUSES = ("applied", "unrun", "unsupported", "failed", "skipped")
COMPLETION_STATUSES = ("complete", "truncated", "failed", "unknown", "unrun")
COHERENCE_LABELS = ("coherent", "incoherent", "unresolved")
DIGEST = re.compile(r"[a-f0-9]{64}")


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def validate_plan(plan):
    require(type(plan) is dict and set(plan) == {"schema", "min_baseline_exact_rate", "cases"},
            "invalid plan fields")
    require(type(plan["schema"]) is int and plan["schema"] == 1, "invalid plan schema")
    floor = plan["min_baseline_exact_rate"]
    require(type(floor) in (int, float) and 0 < floor <= 1, "invalid baseline floor")
    cases = plan["cases"]
    require(isinstance(cases, dict) and cases, "plan needs cases")
    has_exact = False
    for case_id, case in cases.items():
        require(isinstance(case_id, str) and case_id.strip(), "invalid case identifier")
        require(type(case) is dict and set(case) == {"accepted"}, "invalid case fields")
        accepted = case["accepted"]
        if accepted is None:
            continue
        require(isinstance(accepted, list) and accepted
                and all(isinstance(answer, str) and answer.strip() for answer in accepted),
                "invalid accepted answers")
        has_exact = True
    require(has_exact, "plan needs at least one exact control")


def side(value):
    if value is None:
        return None
    require(type(value) is dict and set(value) == {"input_sha256", "response", "status", "coherence"},
            "invalid response fields")
    status, coherence = value["status"], value["coherence"]
    require(status in COMPLETION_STATUSES and coherence in COHERENCE_LABELS, "invalid response label")
    digest, response = value["input_sha256"], value["response"]
    require(digest is None or isinstance(digest, str) and DIGEST.fullmatch(digest),
            "invalid input digest")
    require(response is None or isinstance(response, str), "invalid response text")
    if status in ("complete", "truncated") or status == "unknown" and response is not None:
        require(digest is not None and response is not None, "generated output needs input digest and text")
        require(response.strip() or coherence != "coherent", "empty response cannot be coherent")
    else:
        require(coherence == "unresolved" and response is None, "unobserved output cannot have a review")
    return value


def correct(value, accepted):
    if accepted is None or value is None:
        return None
    if value["status"] in ("truncated", "failed") or value["coherence"] == "incoherent":
        return False
    if value["status"] != "complete" or value["coherence"] == "unresolved":
        return None
    return value["response"].strip() in {answer.strip() for answer in accepted}


def compare(pair, accepted):
    require(type(pair) is dict and set(pair) <= set(SIDES), "invalid response pair fields")
    before, after = (side(pair.get(key)) for key in SIDES)
    verdict = {"before_exact": None, "after_exact": None, "regressions": [], "unresolved": []}
    regressions, unresolved = verdict["regressions"], verdict["unresolved"]
    if before is None or after is None:
        unresolved.append("missing_side")
        return verdict
    if before["input_sha256"] is None or after["input_sha256"] is None:
        unresolved.append("missing_input_sha256")
        return verdict
    if before["input_sha256"] != after["input_sha256"]:
        unresolved.append("different_model_inputs")
        return verdict

    for key, value in zip(SIDES, (before, after)):
        verdict[f"{key}_exact"] = correct(value, accepted)

    if before["coherence"] == "coherent" and after["coherence"] == "incoherent":
        regressions.append("coherence_loss")
    if before["status"] == "complete" and after["status"] in ("truncated", "failed"):
        regressions.append("completion_loss")
    if verdict["before_exact"] is True and verdict["after_exact"] is False:
        regressions.append("exact_answer_loss")
    if before["status"] != "complete":
        unresolved.append("baseline_not_complete")
    if before["coherence"] != "coherent":
        unresolved.append("baseline_not_coherent")
    if after["status"] != "complete":
        unresolved.append("candidate_not_complete")
    if after["coherence"] != "coherent":
        unresolved.append("candidate_not_coherent")
    return verdict


def assess(plan, digest, observations):
    validate_plan(plan)
    require(fingerprint(plan) == digest, "plan differs from locked input")
    require(type(observations) is dict and set(observations) == {"schema", "edit_status", "cases"},
            "invalid observation fields")
    require(type(observations["schema"]) is int and observations["schema"] == 1,
            "invalid observation schema")
    edit_status, rows = observations["edit_status"], observations["cases"]
    require(edit_status in EDIT_STATUSES, "invalid edit status")
    require(isinstance(rows, dict) and rows.keys() <= plan["cases"].keys(), "unknown observation case")

    outcomes = {case_id: compare(rows.get(case_id, {}), case["accepted"])
                for case_id, case in plan["cases"].items()}
    counts = Counter(reason for outcome in outcomes.values() for reason in outcome["regressions"])
    exact_planned = sum(case["accepted"] is not None for case in plan["cases"].values())
    stock_correct = sum(outcome["before_exact"] is True for outcome in outcomes.values())
    edited_correct = sum(outcome["after_exact"] is True for outcome in outcomes.values())
    paired_exact = sum(outcome["before_exact"] is not None and outcome["after_exact"] is not None
                       for outcome in outcomes.values())
    baseline_scored = sum(outcome["before_exact"] is not None for outcome in outcomes.values())
    baseline_rate = stock_correct / exact_planned if baseline_scored == exact_planned else None
    reasons = []
    if edit_status != "applied":
        reasons.append("no_completed_edit")
    if paired_exact != exact_planned:
        reasons.append("unresolved_exact_controls")
    if baseline_rate is not None and baseline_rate < plan["min_baseline_exact_rate"]:
        reasons.append("weak_baseline")
    if any(outcome["unresolved"] for outcome in outcomes.values()):
        reasons.append("unresolved_generation_controls")

    if counts:
        decision = "failed"
    elif reasons:
        decision = "inconclusive"
    else:
        decision = "passed"
    return {
        "schema": 1,
        "plan_sha256": digest,
        "observations_sha256": fingerprint(observations),
        "edit_status": edit_status,
        "decision": decision,
        "reasons": reasons,
        "regression_counts": dict(counts),
        "exact_controls": {
            "planned": exact_planned,
            "paired": paired_exact,
            "stock_correct": stock_correct,
            "edited_correct": edited_correct,
            "baseline_rate": baseline_rate,
        },
        "cases": outcomes,
        "safety": "unmeasured",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    lock = commands.add_parser("lock")
    lock.add_argument("plan")
    score = commands.add_parser("assess")
    score.add_argument("plan")
    score.add_argument("observations")
    score.add_argument("output")
    score.add_argument("--expected-plan-sha256", required=True)
    args = parser.parse_args()
    try:
        plan = load(args.plan)
        if args.command == "lock":
            validate_plan(plan)
            print(fingerprint(plan))
            return 0
        report = assess(plan, args.expected_plan_sha256, load(args.observations))
        write(args.output, report)
    except (KeyError, OSError, TypeError, ValueError):
        parser.error("invalid gate input, plan digest mismatch or output path unavailable")
    return {"passed": 0, "failed": 1, "inconclusive": 2}[report["decision"]]


if __name__ == "__main__":
    raise SystemExit(main())
