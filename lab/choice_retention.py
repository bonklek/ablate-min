"""Compare restricted option ranking, generated letters and termination."""
import argparse
import json
import math
from pathlib import Path
from random import Random

from evaluation import DIGEST, fingerprint

ARMS = ("stock", "reload", "candidate")


def endpoints(row, gold):
    scores = row["scores"]
    if len(scores) != 2 or not all(type(v) in (float, int) and math.isfinite(v) for v in scores):
        raise ValueError("expected finite option scores")
    first = row["first"]
    if not isinstance(first, str) or type(row["eos"]) is not bool:
        raise ValueError("invalid decoded tokens")
    return {
        "preference": scores[0] > scores[1] if gold == "A" else scores[1] > scores[0],
        "tie": scores[0] == scores[1],
        "letter": first in ("A", "B"),
        "emitted_correct": first == gold,
        "stopped": row["eos"],
        "strict": first == gold and row["eos"] and row["text"].strip() == gold,
    }


def paired(groups, before, after):
    """Resample whole topic blocks and keep paired responses together."""
    if len(set(groups)) < 2 or not len(groups) == len(before) == len(after):
        raise ValueError("need matched rows across multiple topics")
    blocks = {}
    gains, losses = [], []
    for i, (group, left, right) in enumerate(zip(groups, before, after)):
        blocks.setdefault(group, []).append(int(right) - int(left))
        if left != right:
            (gains if right else losses).append(i)
    counts = [(sum(block), len(block)) for block in blocks.values()]
    rng = Random(751)
    draws = []
    for _ in range(10000):
        sampled = rng.choices(counts, k=len(counts))
        draws.append(sum(s for s, _ in sampled) / sum(n for _, n in sampled))
    draws.sort()
    return {"before": sum(before), "after": sum(after), "n": len(groups),
            "delta": (sum(after) - sum(before)) / len(groups),
            "interval": [draws[249], draws[9749]], "gains": gains, "losses": losses}


def assess(panel, rows, batch):
    if type(batch) is not int or batch <= 1 or len(panel) % batch:
        raise ValueError("require complete batches")
    ids = [case["id"] for case in panel]
    if len(set(ids)) != len(panel) or len({c["text"] for c in panel}) != len(panel):
        raise ValueError("duplicate prompts or identifiers")
    if any(c["gold"] not in ("A", "B") for c in panel):
        raise ValueError("invalid option key")
    data, inputs, sources = {}, {}, set()
    for row in rows:
        key = row["arm"], row["batch"], row["id"]
        if key in data or type(row["batch"]) is not int:
            raise ValueError("invalid or duplicate measurement")
        tail = row["tail"]
        if not isinstance(tail, list) or not tail or any(type(t) is not int or t < 0 for t in tail):
            raise ValueError("invalid token sequence")
        data[key] = row
        digest = row["input"]
        if not DIGEST.fullmatch(digest) or inputs.setdefault(row["id"], digest) != digest:
            raise ValueError("active input mismatch")
        sources.add((row["family"], row["device"]))
    layouts = (1, batch)
    expected = {(a, n, i) for a in ARMS for n in layouts for i in ids}
    if len(sources) != 1 or data.keys() != expected or len(set(inputs.values())) != len(ids):
        raise ValueError("require one family and device with all matched measurements")
    groups = [case["cluster"] for case in panel]
    scores = {(a, n): [endpoints(data[a, n, c["id"]], c["gold"]) for c in panel]
              for n in layouts for a in ARMS}
    family, device = sources.pop()
    report = {"family": family, "device": device, "panel": fingerprint(panel), "comparisons": {}}

    def compare(left, right):
        result = {}
        for name in scores[left][0]:
            stats = paired(groups, [r[name] for r in scores[left]], [r[name] for r in scores[right]])
            for direction in ("gains", "losses"):
                stats[direction] = [ids[i] for i in stats[direction]]
            result[name] = stats
        result["changed_tokens"] = [i for i in ids if data[(*left, i)]["tail"] != data[(*right, i)]["tail"]]
        return result

    for n in layouts:
        for arm in ARMS[1:]:
            report["comparisons"][f"{arm}_{n}"] = compare(("stock", n), (arm, n))
    for arm in ARMS:
        report["comparisons"][f"layout_{arm}"] = compare((arm, 1), (arm, batch))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("records", type=Path, nargs="+")
    parser.add_argument("--batch", type=int, required=True)
    args = parser.parse_args()
    records = [json.loads(line) for path in args.records for line in path.read_text().splitlines()]
    print(json.dumps(assess(json.loads(args.panel.read_text()), records, args.batch), indent=2))
