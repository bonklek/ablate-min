"""Compare layout and token limits separately on a complete generation grid."""

import argparse
from collections import Counter
from itertools import product

from architecture_coverage import digest, require
from collect_generation_pairs import validate_cases
from evaluation import fingerprint
from response_review import load, write

LAYOUTS = ("singleton", "padded")


def identity(response):
    return (response["output_sha256"], response["text_sha256"], response["termination"])


def index_grid(report, cases):
    meta, arms = report["metadata"], report["arms"]
    require(type(report["schema"]) is int and report["schema"] == 1 and fingerprint(cases) == meta["cases_sha256"], "case lock mismatch")
    require({"stock", "roundtrip"} <= arms.keys(), "missing control")
    require(meta["generation"]["do_sample"] is False and meta["generation"]["num_beams"] == 1
            and meta["generation"].get("forced_eos_token_id") is None,
            "expected greedy decoding")
    caps, seeds, size = meta["caps"], meta["seeds"], meta["batch_size"]
    require(len(caps) == 2 and 0 < caps[0] < caps[1] and len(seeds) == len(set(seeds)) >= 2
            and all(type(value) is int and value >= 0 for value in caps + seeds)
            and type(size) is int and 2 <= size <= len(cases), "invalid schedule")
    for arm in arms.values():
        require(arm["status"] == "collected" and digest(arm["template_sha256"])
                and arm["template_sha256"] == arms["stock"]["template_sha256"],
                "failed arm or template mismatch")
    ids = [c["id"] for c in cases]
    groups = {}
    for start in range(0, len(ids), size):
        primary = ids[start:start + size]
        for key in primary:
            groups[key] = primary + ids[:size - len(primary)]
    required = set(product(ids, LAYOUTS, caps, seeds))
    cells, inputs, layouts, batches = {}, {}, {}, {}
    for row in report["rows"]:
        key, layout, cap, seed = cell = tuple(row[k] for k in ("id", "layout", "max_new_tokens", "seed"))
        require(type(seed) is int and type(cap) is int and cell in required and cell not in cells and row["arms"].keys() == arms.keys(),
                "unknown, repeated or incomplete cell")
        cells[cell] = row["arms"]
        for value in row["arms"].values():
            expected = [key] if layout == "singleton" else groups[key]
            require(value["group_case_ids"] == expected, "batch composition changed")
            require(all(digest(value[k + "_sha256"]) for k in
                        ("input", "padded_input", "group_input", "output", "text")), "missing digest")
            require(inputs.setdefault(key, value["input_sha256"]) == value["input_sha256"],
                    "effective input changed")
            require(batches.setdefault(tuple(expected), value["group_input_sha256"])
                    == value["group_input_sha256"], "inconsistent batch digest")
            layout_key = value["group_input_sha256"], value["padded_input_sha256"]
            require(layouts.setdefault((key, layout), layout_key) == layout_key, "layout input changed")
            count, end = value["generated_tokens"], value["termination"]
            require(type(count) is int and 0 <= count <= cap and (
                (end == "eos" and count > 0) or (end == "token_limit" and count == cap)
                or (end == "early_stop" and count < cap)), "invalid stopping metadata")
            require(value["text_sha256"] == fingerprint(value["text"])
                    and value["blank"] is (not value["text"].strip()), "text identity mismatch")
        require(identity(row["arms"]["stock"]) == identity(row["arms"]["roundtrip"]),
                "unchanged roundtrip drift")
    require(cells.keys() == required, "incomplete grid")
    return cells


def describe(values, expected):
    if len({identity(value) for value in values}) != 1:
        return {"state": "unstable", "exact": None}
    value = values[0]
    end = value["termination"]
    return {"state": "blank" if value["blank"] else end,
            "termination": end, "output_sha256": value["output_sha256"],
            "text_sha256": value["text_sha256"],
            "exact": None if expected is None else end == "eos" and value["text"].strip() == expected.strip()}


def contrast(left, right):
    if "unstable" in (left["state"], right["state"]):
        return "unresolved"
    if left["exact"] != right["exact"]:
        return "gained" if right["exact"] else "lost"
    if left["state"] != right["state"] or left["termination"] != right["termination"]:
        return "stopping_changed"
    if left["text_sha256"] != right["text_sha256"]:
        return "text_changed"
    return "tokens_changed" if left["output_sha256"] != right["output_sha256"] else "unchanged"


def analyze(report, roster):
    cases = validate_cases(roster)
    cells = index_grid(report, cases)
    meta = report["metadata"]
    low, high = meta["caps"]
    result = {}
    for arm in report["arms"]:
        details, counts = {}, {}
        for case in cases:
            key = case["id"]
            values = {(layout, cap): describe(
                [cells[key, layout, cap, seed][arm] for seed in meta["seeds"]], case.get("expected"))
                for layout, cap in product(LAYOUTS, meta["caps"])}
            changes = {f"batch_at_{cap}": contrast(values["singleton", cap], values["padded", cap])
                       for cap in meta["caps"]}
            changes.update({f"extend_{layout}": contrast(values[layout, low], values[layout, high])
                            for layout in LAYOUTS})
            for name, state in changes.items():
                counts.setdefault(name, Counter())[state] += 1
            details[key] = {"cells": {f"{layout}_{cap}": value for (layout, cap), value in values.items()},
                            "contrasts": changes}
        result[arm] = {"counts": counts, "cases": details}
    return {"schema": 1, "report_sha256": fingerprint(report), "cases_sha256": fingerprint(cases),
            "case_count": len(cases), "arms": result, "scope": "descriptive"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("collection", "cases", "output"):
        parser.add_argument(arg)
    args = parser.parse_args()
    try:
        write(args.output, analyze(load(args.collection), load(args.cases)))
    except (ValueError, TypeError, KeyError, AttributeError, OSError):
        parser.error("invalid or incomplete comparison, control mismatch or unavailable output")


if __name__ == "__main__":
    main()
