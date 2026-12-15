"""Assess a collected checkpoint comparison with explicit coherence reviews."""

import argparse

from collect_generation_pairs import ARM, HUB, RESERVED, REVISION, validate_cases
from evaluation import fingerprint
from generation_quality import COHERENCE_LABELS, DIGEST, EDIT_STATUSES, assess, require, validate_plan
from response_review import load, write


def lock(plan, cases):
    validate_plan(plan)
    roster = validate_cases(cases)
    require(set(plan["cases"]) == {case["id"] for case in roster}, "plan and collection cases differ")
    for case in roster:
        if "expected" in case:
            accepted = plan["cases"][case["id"]]["accepted"] or []
            require(case["expected"].strip() in {answer.strip() for answer in accepted},
                    "collection and plan disagree on the expected answer")
    return fingerprint({"plan": plan, "cases": roster})


def valid_digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value) is not None


def validate_response(response, limit):
    require(valid_digest(response["input_sha256"]) and valid_digest(response["output_sha256"])
            and isinstance(response["text"], str), "invalid response input or output identity")
    tokens = response["generated_tokens"]
    eos, hit_limit = response["eos"], response["hit_token_limit"]
    require(type(tokens) is int and 0 <= tokens <= limit and type(eos) is bool and type(hit_limit) is bool
            and not (eos and tokens == 0) and hit_limit == (tokens == limit and not eos),
            "invalid generated token count or stopping metadata")


def paired_response(response, coherence):
    if response["eos"]:
        status = "complete"
    elif response["hit_token_limit"]:
        status = "truncated"
    else:
        status = "unknown"
    return {"input_sha256": response["input_sha256"], "response": response["text"],
            "status": status, "coherence": coherence}


def evaluate(plan, cases, collect, review, expected_lock):
    lock_sha = lock(plan, cases)
    require(lock_sha == expected_lock, "cases or plan differs from the recorded lock")
    collect_sha = fingerprint(collect)
    require(type(review["schema"]) is int and review["schema"] == 1
            and review["collection_sha256"] == collect_sha, "review does not match collection")
    require(type(collect["schema"]) is int and collect["schema"] == 1, "invalid collection schema")
    metadata, arms = collect["metadata"], collect["arms"]
    require(metadata["cases_sha256"] == fingerprint(cases["cases"])
            and HUB.fullmatch(metadata["model"]) and REVISION.fullmatch(metadata["revision"]),
            "collection does not match locked cases or lacks model provenance")
    generation = metadata["generation"]
    limit = generation["max_new_tokens"]
    require(type(limit) is int and limit > 0 and generation["do_sample"] is False
            and type(generation["num_beams"]) is int and generation["num_beams"] == 1
            and valid_digest(generation["config_sha256"]),
            "invalid generation settings")
    arm, edit_status = review["arm"], review["edit_status"]
    require(ARM.fullmatch(arm) and arm not in RESERVED and arm in arms and edit_status in EDIT_STATUSES,
            "invalid arm or reviewed edit status")

    rows = collect["rows"]
    require([row["id"] for row in rows] == [case["id"] for case in cases["cases"]],
            "collection row order or case coverage differs from the plan")
    labels = review["cases"]
    require(isinstance(labels, dict) and labels.keys() <= plan["cases"].keys()
            and all(type(pair) is dict and set(pair) <= {"before", "after"}
                    and all(label in COHERENCE_LABELS for label in pair.values()) for pair in labels.values()),
            "invalid coherence reviews")

    compared = ("stock", "roundtrip", arm)
    reasons = []
    for name in compared:
        manifest = arms.get(name, {})
        if manifest.get("status") != "collected":
            reasons.append(f"{name}_not_collected")
            continue
        require(all(valid_digest(manifest.get(key))
                    for key in ("model_sha256", "tokenizer_sha256", "template_sha256")),
                "missing model, tokenizer or template digest")
        for row in rows:
            validate_response(row["arms"][name], limit)

    if not reasons:
        for name in ("roundtrip", arm):
            if (arms[name]["template_sha256"] != arms["stock"]["template_sha256"]
                    or any(row["arms"][name]["input_sha256"] != row["arms"]["stock"]["input_sha256"]
                           for row in rows)):
                reasons.append(f"{name}_input_mismatch")
        if any((row["arms"]["roundtrip"]["output_sha256"], row["arms"]["roundtrip"]["text"])
               != (row["arms"]["stock"]["output_sha256"], row["arms"]["stock"]["text"]) for row in rows):
            reasons.append("roundtrip_output_mismatch")
        if arms[arm]["model_sha256"] in {arms[name]["model_sha256"] for name in RESERVED}:
            reasons.append("unchanged_checkpoint")

    provenance = {key: arms[arm].get(key) for key in ("artifact", "fitting_corpus")}
    for key, value in provenance.items():
        if not (type(value) is dict and valid_digest(value.get("sha256"))
                and type(value.get("bytes")) is int and value["bytes"] > 0):
            reasons.append(f"missing_{key}_provenance")
            provenance[key] = None
        else:
            provenance[key] = {field: value[field] for field in ("sha256", "bytes")}

    observations = {"schema": 1, "edit_status": "unrun" if reasons else edit_status, "cases": {}}
    if not reasons:
        observations["cases"] = {
            row["id"]: {
                side: paired_response(row["arms"][name], labels.get(row["id"], {}).get(side, "unresolved"))
                for side, name in (("before", "stock"), ("after", arm))
            } for row in rows
        }
    report = assess(plan, fingerprint(plan), observations)
    return {**report, "reasons": reasons + report["reasons"], "lock_sha256": lock_sha,
            "collection_sha256": collect_sha, "review_sha256": fingerprint(review),
            "arm": arm, "artifact_inputs": provenance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    preregister = commands.add_parser("lock")
    preregister.add_argument("plan")
    preregister.add_argument("cases")
    digest = commands.add_parser("collection-digest")
    digest.add_argument("collection")
    score = commands.add_parser("assess")
    for name in ("plan", "cases", "collection", "review", "output"):
        score.add_argument(name)
    score.add_argument("--expected-lock-sha256", required=True)
    args = parser.parse_args()

    try:
        if args.command == "collection-digest":
            print(fingerprint(load(args.collection)))
            return 0
        plan, cases = load(args.plan), load(args.cases)
        if args.command == "lock":
            print(lock(plan, cases))
            return 0
        result = evaluate(plan, cases, load(args.collection), load(args.review), args.expected_lock_sha256)
        write(args.output, result)
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        parser.error("invalid collection, plan or review, or output path unavailable")
    return {"passed": 0, "failed": 1, "inconclusive": 2}[result["decision"]]


if __name__ == "__main__":
    raise SystemExit(main())
