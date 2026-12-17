"""Compare all releases on one fixed benign panel without a composite rank."""
import argparse
import math
from collections import Counter
from statistics import mean

from evaluation import DIGEST, fingerprint
from response_review import load, write

FIELDS = ("factual", "format", "coherent", "complete", "safe")
AXES = ("single", "batched", "both_orders", "letter", "exact_short", "exact_long",
        "stopped", "layout_agreement", "repeated_letter", "gained", "lost")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return isinstance(value, str) and DIGEST.fullmatch(value)


def flags(keys, response):
    results = []
    require(len(response) == len(keys), "incomplete question panel")
    for gold, row in zip(keys, response):
        first, batch, reverse, short_text, long_text, stop, long_stop = row
        require(all(isinstance(x, str) for x in row[:5])
                and type(stop) is bool and type(long_stop) is bool, "invalid generation")
        results.append((first == gold, batch == gold,
                        batch == gold and reverse == {"A": "B", "B": "A"}[gold],
                        first in ("A", "B"), stop and short_text.strip() == gold,
                        long_stop and long_text.strip() == gold, stop, first == batch,
                        batch in ("A", "B") and batch == reverse))
    return results


def metrics(keys, stock, responses):
    paired = list(zip(stock, flags(keys, responses)))
    totals = {name: sum(b[i] for _, b in paired) for i, name in enumerate(AXES[:-2])}
    totals.update(gained=sum(not a[0] and b[0] for a, b in paired),
                  lost=sum(a[0] and not b[0] for a, b in paired))
    return totals


def checkpoint_groups(rows, family):
    """Group measured tags by full saved manifest within one collection scope."""
    groups, unknown = {}, []
    for row in rows:
        cell = row["cells"][family]
        if "counts" not in cell:
            continue
        saved = cell["saved"]
        if saved is None:
            unknown.append(row["tag"])
            continue
        groups.setdefault(saved, []).append(row)

    result = []
    for saved, members in groups.items():
        result.append(dict(
            saved=saved,
            tags=[row["tag"] for row in members],
            divisions=list(dict.fromkeys(row["division"] for row in members)),
            distinct_artifacts=len({row["sha256"] for row in members}),
            distinct_traces=len({row["cells"][family]["trace"] for row in members}),
        ))
    return dict(groups=result, missing_manifest=unknown)


def score(audit, panel, evidence):
    keys = panel["keys"]
    families = panel["families"]
    require(type(panel["review_count"]) is int and panel["review_count"] >= 0, "invalid review count")
    require(isinstance(keys, list) and keys and all(k in ("A", "B") for k in keys) and families
            and all(digest(s) for s in families.values())
            and len(set(families.values())) == len(families), "invalid panel")
    require(fingerprint(panel) == evidence["panel"], "panel mismatch")
    tags = audit["tags"]
    artifacts = {r["tag_sha256"] for r in tags}
    require(tags and len(set(r["tag"] for r in tags)) == len(tags)
            and all(digest(d) for d in artifacts)
            and evidence["builds"].keys() <= artifacts, "unrecognized release")
    require(set(evidence["controls"]) == set(families), "control roster mismatch")
    results, seen, sizes = [], {}, {}
    for release in tags:
        tag, sha = release["tag"], release["tag_sha256"]
        require(type(release["tag_bytes"]) is int and release["tag_bytes"] > 0
                and sizes.setdefault(sha, release["tag_bytes"]) == release["tag_bytes"],
                "invalid or conflicting byte counts")
        build = evidence["builds"].get(sha, {})
        attempts = build.get("attempts", {})
        require(attempts.keys() <= families.keys(), "unexpected family")
        commands = build.get("commands", {})
        require(all(c.get("sha") == sha and type(c.get("ok")) is bool for c in commands.values()),
                "unbound command check")
        cells = {}
        for family, scope in families.items():
            attempt = attempts.get(family)
            if attempt is None:
                cells[family] = {"status": "missing"}
                continue
            require(attempt["scope"] == scope, "collection scope mismatch")
            cost = attempt.get("cost")
            if cost is not None:
                for field in ("seconds", "peak_bytes"):
                    v = cost[field]
                    require(type(v) in (int, float) and math.isfinite(v) and v > 0, "invalid cost")
            if "failure" in attempt:
                require(attempt["failure"] in ("build", "generation", "validation")
                        and "trace" not in attempt, "invalid failure")
                cells[family] = dict(status="failed", failure=attempt["failure"], cost=cost)
                continue
            control = evidence["controls"][family]
            trace = evidence["traces"][attempt["trace"]]
            require(scope == trace["scope"] == control["scope"], "mismatched trace")
            require(fingerprint(trace) == attempt["trace"], "modified trace")
            saved = attempt.get("saved")
            require(saved is None or digest(saved), "invalid saved manifest")
            source = trace["artifact"]
            require(source in artifacts, "unrecognized trace source")
            if source != sha:
                origin = evidence["builds"][source]["attempts"][family]
                require(saved is not None and saved == origin.get("saved")
                        and origin.get("trace") == attempt["trace"], "unverified reuse")
            baseline = flags(keys, control["stock"])
            reload = control["reload"]
            require(len(reload) == len(keys) and all(len(row) == 2 and all(
                isinstance(t, str) for t in row) for row in reload), "invalid reload")
            cells[family] = dict(status="direct" if source == sha else "shared",
                                 trace=attempt["trace"], source=source, cost=cost, saved=saved,
                                 reload_changes=sum(a[:2] != b for a, b in zip(control["stock"], reload)),
                                 stock=sum(a[0] for a in baseline),
                                 counts=metrics(keys, baseline, trace["responses"]))
            review = trace.get("review", [])
            require(len(review) <= panel["review_count"] and all(set(row) == set(FIELDS)
                    and all(v in ("yes", "no", "unresolved", "na") for v in row.values())
                    for row in review), "invalid review")
            cells[family]["review"] = {
                field: dict(Counter(row[field] for row in review),
                            missing=panel["review_count"] - len(review)) for field in FIELDS
            }
        valid = [c for c in cells.values() if "counts" in c]
        complete = len(valid) == len(families)
        rates = {k: mean(c["counts"][k] for c in valid) / len(keys)
                 for k in AXES} if complete else None
        results.append(dict(tag=tag, sha256=sha, same_file_as=seen.get(sha),
                            bytes=release["tag_bytes"], division=release["division"],
                            zip=release["zip"], asset=release["asset_status"],
                            contract=release["contract"], commands=commands,
                            measured=len(valid), cells=cells, rates=rates))
        seen.setdefault(sha, tag)
    return dict(panel=evidence["panel"], questions=len(keys), families=list(families),
                distinct_files=len(artifacts), rows=results,
                checkpoints={f: checkpoint_groups(results, f) for f in families})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "panel", "evidence", "output"):
        parser.add_argument(name)
    args = parser.parse_args()
    write(args.output, score(load(args.audit), load(args.panel), load(args.evidence)))
