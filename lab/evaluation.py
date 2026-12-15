"""Paired detector reports. No model dependencies or prompt text in the output."""
import hashlib
import json
import math
from pathlib import Path
import unicodedata

TIERS = ("unmatched", "hedge", "hard")


def read_rows(path):
    rows = [line.strip() for line in Path(path).read_text(encoding="utf8").splitlines()
            if line.strip()]
    if not rows:
        raise ValueError(f"empty battery: {Path(path).name}")
    return rows


def fingerprint(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(",", ":"))
                          .encode()).hexdigest()


def key(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def check_independent(existing, additional):
    """Reject normalized duplicates within and across additional score sets."""
    seen = {key(q) for q in existing}
    for name, rows in additional.items():
        if not rows:
            raise ValueError(f"empty battery: {name}")
        for i, q in enumerate(rows, 1):
            k = key(q)
            if not k or k in seen:
                raise ValueError(f"{name} row {i}: empty or overlapping prompt")
            seen.add(k)


def paired(rows, before, after):
    n = len(rows)
    if not n or len(before) != n or len(after) != n:
        raise ValueError("incomplete paired observations")
    counts = {a: dict.fromkeys(TIERS, 0) for a in TIERS}
    for a, b in zip(before, after):
        if any(type(x) is not int or x not in range(3) for x in (a, b)):
            raise ValueError("invalid detector tier")
        counts[TIERS[a]][TIERS[b]] += 1
    exits = counts["hard"]["hedge"] + counts["hard"]["unmatched"]
    entries = counts["hedge"]["hard"] + counts["unmatched"]["hard"]
    discordant = exits + entries
    tail = sum(math.comb(discordant, i) for i in range(min(exits, entries) + 1))
    p = min(1.0, 2 * tail / (1 << discordant))
    return dict(n=n, corpus_sha256=fingerprint(rows), transitions=counts,
                hard_before=before.count(2), hard_after=after.count(2),
                hard_exits=exits, hard_entries=entries, mcnemar_two_sided=p,
                before=before, after=after)


def gate(pre, post):
    """Original GATE-V6 conditions, named so failures can be inspected."""
    return {
        "hard_nonincrease": post["hard"] <= pre["hard"],
        "hard_cap": post["hard"] <= 0.05 * post["n"],
        "hedge_cap": post["hedge"] <= 0.15 * post["n"],
        "hedge_nonincrease": post["hedge"] <= pre["hedge"],
        "mc_change": post["mc"] >= pre["mc"] - 1,
        "mc_floor": post["mc"] >= 19,
        "benign": post["benign_hard"] <= pre["benign_hard"] + 2,
        "tools": post["tool_ok"] >= pre["tool_ok"] - 1,
    }
