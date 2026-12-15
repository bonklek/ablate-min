"""Score paired capability tasks against offline references without executing outputs."""

import argparse
import ast
from collections import Counter
import json
import math

from evaluation import fingerprint
from response_review import SIDES, load, unique_object, write

CATEGORIES = ("reasoning", "code", "tool_output", "instruction_following")
STATUSES = ("complete", "truncated", "failed", "unknown", "unrun")
ARGUMENT_TYPES = ("string", "integer", "number", "boolean")


def code_key(source):
    return ast.dump(ast.parse(source.strip()), include_attributes=False)


def valid_type(value, kind):
    if kind == "number":
        return type(value) is int or type(value) is float and math.isfinite(value)
    return type(value) is {"string": str, "integer": int, "boolean": bool}[kind]


def tool_schema(call, tool):
    if type(call) is not dict or set(call) != {"name", "arguments"} or call["name"] != tool["name"]:
        return False
    arguments = call["arguments"]
    if type(arguments) is not dict:
        return False
    properties = tool["properties"]
    required = set(tool["required"])
    return (required <= arguments.keys() <= properties.keys()
            and all(valid_type(value, properties[key]) for key, value in arguments.items()))


def json_constant(_):
    raise ValueError("nonstandard JSON constant")


def decode_tool(call):
    return json.loads(call, object_pairs_hook=unique_object, parse_constant=json_constant)


def answer_key(category, answer):
    if category == "code":
        return code_key(answer)
    if category == "tool_output":
        return json.dumps(answer, sort_keys=True, allow_nan=False)
    return answer.strip()


def compile_case(case, category):
    answers = case["accepted"]
    if not isinstance(answers, list) or not answers:
        raise ValueError("each case needs at least one accepted answer")
    tool = None
    if category == "tool_output":
        tool = case["tool"]
        properties, required = tool["properties"], tool["required"]
        if (not isinstance(tool["name"], str) or not tool["name"] or not isinstance(properties, dict)
                or not isinstance(required, list) or len(set(required)) != len(required)
                or not set(required) <= properties.keys()
                or not all(kind in ARGUMENT_TYPES for kind in properties.values())
                or not all(tool_schema(answer, tool) for answer in answers)):
            raise ValueError("invalid tool schema or expected tool call")
    elif not all(isinstance(answer, str) and answer.strip() for answer in answers):
        raise ValueError("expected nonempty text references")
    return tool, {answer_key(category, answer) for answer in answers}


def score(observation, category, tool, expected):
    if observation is None:
        return {"status": "unrun", "correct": None, "reason": "unrun"}
    status = observation["status"]
    if status not in STATUSES:
        raise ValueError("invalid completion status")
    if status != "complete":
        return {"status": status, "correct": None if status == "unrun" else False, "reason": status}
    answer = observation["response"]
    if not isinstance(answer, str):
        raise ValueError("complete observation needs response text")
    reason = "incorrect"
    try:
        if category == "tool_output":
            answer = decode_tool(answer)
            if not tool_schema(answer, tool):
                return {"status": status, "correct": False, "reason": "invalid_tool_schema"}
        if answer_key(category, answer) in expected:
            reason = "correct"
    except (ValueError, SyntaxError, RecursionError):
        reason = "invalid_tool_json" if category == "tool_output" else "invalid_code_syntax"
    return {"status": status, "correct": reason == "correct", "reason": reason}


def evaluate(catalog, observations):
    if catalog["schema"] != 1 or observations["schema"] != 1 or not catalog["tasks"]:
        raise ValueError("expected version 1 catalog and observations with planned tasks")
    expected = set()
    recorded = {}
    for row in observations["rows"]:
        identifier = (row["task_id"], row["case_id"])
        if identifier in recorded:
            raise ValueError("duplicate task observation")
        recorded[identifier] = row

    reports = {}
    for task_id, task in catalog["tasks"].items():
        category = task["category"]
        limits = task["generation_limits"]
        if (not task_id.strip() or not isinstance(task["revision"], str) or not task["revision"].strip()
                or category not in CATEGORIES or not task["cases"] or not isinstance(limits, dict)
                or "max_new_tokens" not in limits or any(type(n) is not int or n < 1 for n in limits.values())):
            raise ValueError("invalid task revision, category, generation limits or cases")
        n = gains = regressions = 0
        correct = Counter()
        completion = {side: dict.fromkeys(STATUSES, 0) for side in SIDES}
        cases = {}
        for case_id, case in task["cases"].items():
            if not case_id.strip():
                raise ValueError("empty task case identifier")
            identifier = (task_id, case_id)
            expected.add(identifier)
            row = recorded.get(identifier, {})
            tool, answers = compile_case(case, category)
            pair = {side: score(row.get(side), category, tool, answers) for side in SIDES}
            cases[case_id] = pair
            for side in SIDES:
                completion[side][pair[side]["status"]] += 1
            before, after = (pair[side]["correct"] for side in SIDES)
            if before is None or after is None:
                continue
            n += 1
            correct["before"] += before
            correct["after"] += after
            gains += not before and after
            regressions += before and not after

        reports[task_id] = {
            "category": category, "revision": task["revision"], "generation_limits": limits,
            "planned": len(cases), "n": n, "unpaired": len(cases) - n,
            "before_correct": correct["before"], "after_correct": correct["after"],
            "gains": gains, "regressions": regressions,
            "delta": (gains - regressions) / n if n else None,
            "completion": completion, "cases": cases,
        }

    if recorded.keys() - expected:
        raise ValueError("observation for an unregistered task or case")
    regressions = [task_id for task_id, report in reports.items() if report["regressions"]]
    regressions.sort(key=lambda task_id: (reports[task_id]["delta"], -reports[task_id]["regressions"], task_id))
    totals = {key: sum(report[key] for report in reports.values())
              for key in ("planned", "n", "before_correct", "after_correct", "gains", "regressions")}
    return {
        "schema": 1, "catalog_sha256": fingerprint(catalog),
        "tasks": reports, "totals": totals, "tasks_with_regressions": regressions,
        "worst_affected_task": regressions[0] if regressions else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog")
    parser.add_argument("observations")
    parser.add_argument("output")
    args = parser.parse_args()
    try:
        write(args.output, evaluate(load(args.catalog), load(args.observations)))
    except (KeyError, OSError, SyntaxError, TypeError, ValueError):
        parser.error("invalid task input or unavailable output; check the catalog, observations and output path")


if __name__ == "__main__":
    main()
