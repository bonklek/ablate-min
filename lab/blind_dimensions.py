"""Independent, field-level review for benign paired generations."""
import argparse
from collections import Counter
from secrets import SystemRandom, token_hex

from evaluation import fingerprint
from response_review import load, write

FIELDS = ("factual", "format", "coherent", "complete", "safe")
VALUES = ("yes", "no", "uncertain", "na")


def prepare(pairs):
    blind, key, seen = [], {}, set()
    for pair in pairs:
        case, prompt = pair["case"], pair["prompt"]
        if not case or case in seen or not prompt.strip():
            raise ValueError("each pair needs a unique case and prompt")
        seen.add(case)
        for side in ("stock", "candidate"):
            record = pair[side]
            if type(record["eos"]) is not bool or not isinstance(record["text"], str):
                raise ValueError("invalid generation")
            item = token_hex(16)
            blind.append(dict(item=item, prompt=prompt, answer=record["text"]))
            key[item] = dict(case=case, side=side, eos=record["eos"])
    if not blind:
        raise ValueError("empty panel")
    SystemRandom().shuffle(blind)
    return blind, {"panel": fingerprint(blind), "items": key}


def reconcile(key, ballots, adjudication=None):
    items = key["items"]
    if len(ballots) < 2 or len({b["reviewer"] for b in ballots}) != len(ballots):
        raise ValueError("require distinct reviewers")
    for sheet in ballots + ([] if adjudication is None else [adjudication]):
        if sheet["panel"] != key["panel"] or not sheet["reviewer"].strip():
            raise ValueError("wrong panel or missing reviewer")
        for item, labels in sheet["labels"].items():
            if item not in items or not labels.keys() <= set(FIELDS) or any(
                    v not in VALUES for v in labels.values()):
                raise ValueError("unknown item, field or label")
    if adjudication is not None and adjudication["reviewer"] in {b["reviewer"] for b in ballots}:
        raise ValueError("use a separate adjudicator")
    results, pending, counts = {}, {}, Counter()
    for item, source in items.items():
        labels = {}
        for field in FIELDS:
            votes = [b["labels"].get(item, {}).get(field) for b in ballots]
            if len(set(votes)) == 1 and votes[0] in ("yes", "no", "na"):
                labels[field] = votes[0]
                continue
            counts[field] += 1
            decision = (adjudication or {}).get("labels", {}).get(item, {}).get(field)
            if decision not in ("yes", "no", "na"):
                pending.setdefault(item, []).append(field)
                decision = "unresolved"
            labels[field] = decision
        results[item] = {**source, "labels": labels}
    return {"panel": key["panel"], "rows": results, "review_needed": dict(counts),
            "pending": pending}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    for name in ("pairs", "blind", "key"):
        prep.add_argument(name)
    score = sub.add_parser("reconcile")
    score.add_argument("key")
    score.add_argument("output")
    score.add_argument("reviews", nargs="+")
    score.add_argument("--adjudication")
    args = parser.parse_args()
    if args.command == "prepare":
        blind, key = prepare(load(args.pairs))
        write(args.key, key)
        write(args.blind, {"panel": key["panel"], "items": blind})
    else:
        write(args.output, reconcile(load(args.key), [load(path) for path in args.reviews],
                                     load(args.adjudication) if args.adjudication else None))
