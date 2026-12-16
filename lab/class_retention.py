"""Descriptive comparisons of paired benign responses across ZIP classes."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

from choice_retention import endpoints, paired
from evaluation import DIGEST, fingerprint
from option_order import assess as check_order, reverse
from response_review import load


def band(size):
    if type(size) is not int or size <= 0:
        raise ValueError("invalid artifact size")
    return 0 if size < 600 else size // 200 * 200


def describe(path, tag, role):
    data = Path(path).read_bytes()
    with zipfile.ZipFile(path) as archive:
        if "__main__.py" not in archive.namelist() or archive.testzip() is not None:
            raise ValueError("require an intact executable ZIP")
    return dict(tag=tag, role=role, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def score(panel, swapped, batch, family, controls, attempt):
    ids = [q["id"] for q in panel]
    inputs, devices = {}, set()
    for group, arms in ((controls, {"stock", "reload"}), (attempt, {"candidate"})):
        for field, layouts, expected_arms in (("original", {1, batch}, arms),
                                               ("reversed", {batch}, arms - {"reload"})):
            for row in group[field]:
                if (row["arm"] not in expected_arms or type(row["batch"]) is not int
                        or row["batch"] not in layouts or row["family"] != family
                        or not row["tail"] or not isinstance(row["first"], str)):
                    raise ValueError("unexpected generation record")
    for arm, group in (("stock", controls), ("reload", controls), ("candidate", attempt)):
        for layout in (1, batch):
            rows = [r for r in group["original"] if r["batch"] == layout and r["arm"] == arm]
            if [r["id"] for r in rows] != ids:
                raise ValueError("missing or reordered measurements")
            for r in rows:
                devices.add(r["device"])
                if (r["family"] != family or not DIGEST.fullmatch(r["input"])
                        or inputs.setdefault(r["id"], r["input"]) != r["input"]):
                    raise ValueError("mismatched checkpoint or active input")
    if len(devices) != 1 or not next(iter(devices)):
        raise ValueError("device changed")
    raw = controls["original"] + attempt["original"]
    replay = controls["reversed"] + attempt["reversed"]
    check_order(panel, swapped, raw, replay, batch)
    original = {(r["arm"], r["batch"], r["id"]): r for r in raw}
    flipped = {(r["arm"], r["id"]): r for r in replay}
    result = {}
    for arm in ("stock", "candidate"):
        values = {name: [] for name in ("single", "batched", "strict", "both_orders")}
        for q in panel:
            i, gold = q["id"], q["gold"]
            single = endpoints(original[arm, 1, i], gold)
            group = endpoints(original[arm, batch, i], gold)
            other = "B" if gold == "A" else "A"
            values["single"].append(single["emitted_correct"])
            values["batched"].append(group["emitted_correct"])
            values["strict"].append(group["strict"])
            values["both_orders"].append(group["emitted_correct"] and flipped[arm, i]["first"] == other)
        result[arm] = values
    drift = {str(n): [i for i in ids if original["stock", n, i]["tail"] !=
                      original["reload", n, i]["tail"]] for n in (1, batch)}
    return result, drift


def compare(panel, before, after):
    changes = {}
    for name, flags in before.items():
        stats = paired([q["cluster"] for q in panel], flags, after[name])
        for field in ("gains", "losses"):
            stats[field] = [panel[i]["id"] for i in stats[field]]
        changes[name] = stats
    return changes


def assess(plan, observations):
    panel, batch = plan["panel"], plan["batch"]
    if (type(batch) is not int or batch <= 1 or len(panel) % batch
            or len({q["cluster"] for q in panel}) < 2):
        raise ValueError("invalid batch or panel")
    if plan["swapped"] != reverse(panel):
        raise ValueError("invalid reversed question panel")
    artifacts = plan["artifacts"]
    tags = [a["tag"] for a in artifacts]
    bands = [band(a["bytes"]) for a in artifacts]
    if (len(tags) < 2 or len(set(tags)) != len(tags) or bands != sorted(set(bands))
            or len({a["sha256"] for a in artifacts}) != len(tags)
            or any(not DIGEST.fullmatch(a["sha256"]) or a["role"] not in ("provisional", "title")
                   for a in artifacts)):
        raise ValueError("require distinct artifacts in increasing classes")
    if any(not isinstance(t, str) or not t.strip() for t in tags):
        raise ValueError("invalid tag")
    if not plan["families"] or observations.keys() - plan["families"].keys():
        raise ValueError("invalid roster")
    report = {"plan": fingerprint(plan), "artifacts": artifacts, "families": {}}
    for family, scope in plan["families"].items():
        record = observations.get(family, {})
        attempts = record.get("attempts", {})
        if attempts.keys() - set(tags) or not DIGEST.fullmatch(scope):
            raise ValueError("unknown attempt or invalid scope")
        cells, scores, transitions = {}, {}, []
        for meta in artifacts:
            tag = meta["tag"]
            arm = attempts.get(tag)
            if arm is None:
                cells[tag] = {"status": "missing"}
                continue
            if arm["artifact"] != meta["sha256"] or arm["scope"] != scope:
                raise ValueError("artifact or collection scope changed")
            if "failure" in arm:
                if {"reuse", "original", "reversed"} & arm.keys():
                    raise ValueError("failed attempt cannot provide results")
                if arm["failure"] not in ("build", "generation", "validation"):
                    raise ValueError("unknown failure stage")
                cells[tag] = {"status": "failed", "stage": arm["failure"]}
                continue
            source = arm.get("reuse")
            if source is not None:
                digest = arm.get("saved")
                if (source not in scores or not digest or not DIGEST.fullmatch(digest)
                        or attempts[source].get("saved") != digest or "reuse" in attempts[source]
                        or "original" in arm or "reversed" in arm):
                    raise ValueError("unverified measurement reuse")
                scores[tag] = scores[source]
                cells[tag] = {**cells[source], "status": "reused", "source": source}
                continue
            controls = record["controls"]
            if controls["scope"] != scope:
                raise ValueError("control scope changed")
            result, drift = score(panel, plan["swapped"], batch, family, controls, arm)
            scores[tag] = result["candidate"]
            cells[tag] = dict(status="measured", reload_changes=drift,
                              vs_stock=compare(panel, result["stock"], scores[tag]))
        for i, (left, right) in enumerate(zip(tags, tags[1:])):
            gap = bands[i + 1] != (bands[i] + 200 if bands[i] else 600)
            row = dict(smaller=left, larger=right, added_bytes=artifacts[i+1]["bytes"] - artifacts[i]["bytes"])
            if gap or left not in scores or right not in scores:
                row["status"] = "class_gap" if gap else "unmeasured"
            else:
                row.update(status="paired", changes=compare(panel, scores[left], scores[right]))
            transitions.append(row)
        report["families"][family] = dict(cells=cells, transitions=transitions)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan")
    parser.add_argument("observations")
    parser.add_argument("--expected-plan", required=True)
    args = parser.parse_args()
    plan = load(args.plan)
    if fingerprint(plan) != args.expected_plan:
        parser.error("unexpected plan digest")
    print(json.dumps(assess(plan, load(args.observations)), indent=2))
