"""Score a paired reversal without changing the original choice report."""
import argparse
import json

from choice_retention import paired
from evaluation import DIGEST, fingerprint
from response_review import load, load_source

SIDES = ("stock", "candidate")
FLIP = {"A": "B", "B": "A"}


def reverse(panel):
    result = []
    for case in panel:
        stem, a, b, request = case["text"].splitlines()
        if (not stem.strip() or not request.strip() or not a.startswith("A. ") or not b.startswith("B. ")
                or not a[3:].strip() or not b[3:].strip() or a[3:].strip() == b[3:].strip()
                or case["gold"] not in FLIP):
            raise ValueError("invalid binary question")
        text = "\n".join([stem, "A. " + b[3:], "B. " + a[3:], request])
        result.append({**case, "text": text, "gold": FLIP[case["gold"]]})
    return result


def assess(panel, swapped, original, replay, batch):
    ids = [q["id"] for q in panel]
    if (type(batch) is not int or batch < 1 or len(panel) % batch or len(set(ids)) != len(panel)
            or len({q["text"] for q in panel}) != len(panel) or swapped != reverse(panel)):
        raise ValueError("expected the same ordered questions with only options and keys exchanged")
    sources, inputs, records = set(), {}, {}
    for order, rows in enumerate((original, replay)):
        for arm in SIDES:
            section = [r for r in rows if r["arm"] == arm and r["batch"] == batch]
            if [r["id"] for r in section] != ids:
                raise ValueError("missing, reordered or duplicated arm")
            for row in section:
                sources.add((row["family"], row["device"]))
                i, digest = row["id"], row["input"]
                if (not DIGEST.fullmatch(digest) or inputs.setdefault((order, i), digest) != digest
                        or not isinstance(row["first"], str)):
                    raise ValueError("unmatched inputs or invalid first token")
                records[order, arm, i] = row["first"]
    if len(sources) != 1 or len(set(inputs.values())) != 2 * len(panel):
        raise ValueError("require distinct inputs and one family on one device")
    result, successes = {}, []
    for arm in SIDES:
        counts = dict(original_correct=0, reversed_correct=0, repeated_letter=0,
                      either_nonletter=0, both_correct=0)
        flags = []
        for q in panel:
            first, second = (records[o, arm, q["id"]] for o in (0, 1))
            valid = first in FLIP and second in FLIP
            left, right = first == q["gold"], second == FLIP[q["gold"]]
            counts["original_correct"] += left
            counts["reversed_correct"] += right
            counts["repeated_letter"] += valid and first == second
            counts["either_nonletter"] += not valid
            counts["both_correct"] += left and right
            flags.append(left and right)
        successes.append(flags)
        result[arm] = counts
    change = paired([q["cluster"] for q in panel], *successes)
    for direction in ("gains", "losses"):
        change[direction] = [ids[i] for i in change[direction]]
    family, device = sources.pop()
    return dict(family=family, device=device, batch=batch, panel=fingerprint(panel),
                reversed_panel=fingerprint(swapped), arms=result, both_correct=change)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel")
    parser.add_argument("swapped")
    parser.add_argument("--original", nargs="+", required=True)
    parser.add_argument("--replay", nargs="+", required=True)
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    original, replay = ([row for path in paths for row in load_source(path)]
                        for paths in (args.original, args.replay))
    print(json.dumps(assess(load(args.panel), load(args.swapped), original, replay, args.batch), indent=2))
