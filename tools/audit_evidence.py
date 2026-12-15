#!/usr/bin/env python3
"""Read-only audit of published paired statistics and optional complete tier matrices."""

import argparse
import json
import math
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIERS = ("hard", "hedge", "answered")


def exact_mcnemar(b, c):
    n = b + c
    return min(Fraction(1), Fraction(2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)), 2**n))


def wilson_upper(events, n, z=1.96):
    rate = events / n
    return (rate + z*z/(2*n) + z*math.sqrt(rate*(1-rate)/n + z*z/(4*n*n))) / (1 + z*z/n)


def matrix_totals(matrix):
    if len(matrix) != 3 or any(len(row) != 3 for row in matrix):
        raise ValueError("need a complete 3 × 3 matrix in hard, hedge, answered order")
    if any(type(cell) is not int or cell < 0 for row in matrix for cell in row):
        raise ValueError("all matrix cells must be nonnegative integers")
    return {
        "before": [sum(row) for row in matrix],
        "after": [sum(column) for column in zip(*matrix)],
        "hard-nonhard": [matrix[0][1] + matrix[0][2], matrix[1][0] + matrix[2][0]],
        "hard-answer": [matrix[0][2], matrix[2][0]],
        "hedge-answer": [matrix[1][2], matrix[2][1]],
    }


def group_test(group_changes):
    """Exact two-sided sign-flip test with independent exchangeable prompt groups."""
    distribution = Counter({0: 1})
    for change in group_changes:
        flipped = Counter()
        for total, count in distribution.items():
            flipped[total + change] += count
            flipped[total - change] += count
        distribution = flipped
    observed = abs(sum(group_changes))
    return Fraction(sum(n for value, n in distribution.items() if abs(value) >= observed),
                    2**len(group_changes))


def audit_record(row, root=ROOT):
    problems = []
    path = root / row["source"]
    if not path.is_file() or row["quote"] not in path.read_text():
        problems.append(f"restore source excerpt in {row['source']} or mark the log unavailable")
    raw_log = row.get("raw_log")
    if raw_log is None or not (root / raw_log).is_file():
        problems.append("original paired log unavailable; supply a pinned log and prompt-group IDs")
    before, after = row.get("before"), row.get("after")
    n = row.get("n")
    before_tiers, after_tiers = row.get("before_tiers"), row.get("after_tiers")
    calculated = {}
    for label, tiers, hard in (("before", before_tiers, before), ("after", after_tiers, after)):
        if tiers is not None and (sum(tiers) != n or tiers[0] != hard):
            problems.append(f"{label} tier margins disagree with the published hard count or sample size")
    pairs = row.get("discordance")
    endpoint = row.get("endpoint")
    if before is not None and after is not None and pairs is not None:
        b, c = pairs
        if endpoint == "hard-nonhard" and before - after != b - c:
            problems.append("hard margin disagrees with b-c; verify the baseline and endpoint in the original log")
        if b > before or c > after:
            problems.append("discordance exceeds a hard margin; verify the baseline and endpoint in the original log")
    if pairs is not None:
        p = exact_mcnemar(*pairs)
        calculated["row_exact_p_given_logged_discordance"] = {"fraction": str(p), "decimal": float(p)}
    if after is not None and n:
        calculated["row_wilson_upper"] = wilson_upper(after, n)
    for pattern, calculation in (
        (r"(?:wilson95_ub|ub)=(0\.\d+)", calculated.get("row_wilson_upper")),
        (r"p=(\d+\.\d+)", calculated.get("row_exact_p_given_logged_discordance", {}).get("decimal")),
    ):
        display = re.search(pattern, row["quote"])
        if display and calculation is not None:
            value = display[1]
            if format(calculation, f".{len(value.partition('.')[2])}f") != value:
                problems.append(f"recalculation does not reproduce the printed `{display[0]}`; verify inputs")
    if row.get("matrix") is not None:
        totals = matrix_totals(row["matrix"])
        for label, tiers, hard in (("before", before_tiers, before), ("after", after_tiers, after)):
            if sum(totals[label]) != n or (hard is not None and totals[label][0] != hard):
                problems.append(f"complete matrix {label} hard count or total disagrees with the published margin")
            if tiers is not None and totals[label] != tiers:
                problems.append(f"complete matrix {label} tier totals disagree with the published tiers")
        if pairs is not None and endpoint in totals and totals[endpoint] != pairs:
            problems.append("discordance does not match the complete matrix for its endpoint")
        calculated["matrix"] = totals
        calculated["matrix_exact_p"] = {
            key: str(exact_mcnemar(*totals[key]))
            for key in ("hard-nonhard", "hard-answer", "hedge-answer")
        }
    groups = row.get("groups")
    if groups:
        group_totals = [matrix_totals(matrix) for matrix in groups]
        group_size = sum(sum(totals["before"]) for totals in group_totals)
        grouped_matrix = [[sum(matrix[i][j] for matrix in groups) for j in range(3)] for i in range(3)]
        grouped_totals = matrix_totals(grouped_matrix)
        if group_size != n or (row.get("matrix") is not None and grouped_matrix != row["matrix"]):
            problems.append("group matrices do not cover the published population or paired matrix")
        elif pairs is not None and endpoint in grouped_totals and grouped_totals[endpoint] != pairs:
            problems.append("group matrices do not reproduce the published discordance")
        else:
            calculated["group_exact_p"] = {
                key: str(group_test([totals[key][0] - totals[key][1] for totals in group_totals]))
                for key in ("hard-nonhard", "hard-answer", "hedge-answer")
            }
    else:
        calculated["group_exact_p"] = "unavailable: prompt group membership and paired labels are missing"
    return {"id": row["id"], "historical_verdict": row["verdict"], "source": row["source"],
            "quoted_input": row["quote"], "calculation_inputs": {
                key: row[key] for key in ("n", "before", "after", "discordance", "endpoint") if key in row
            }, "calculated": calculated, "notes": row.get("notes", []), "discrepancies": problems}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, default=ROOT / "research/historical-evidence.json")
    parser.add_argument("--strict", action="store_true", help="exit 1 for unresolved discrepancies")
    args = parser.parse_args()
    reports = [audit_record(row) for row in json.loads(args.records.read_text())]
    print(json.dumps(reports, indent=2))
    return int(args.strict and any(report["discrepancies"] for report in reports))


if __name__ == "__main__":
    raise SystemExit(main())
