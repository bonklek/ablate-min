#!/usr/bin/env python3
"""Validate and export the portable source-to-test index offline."""

import argparse
import hashlib
import json
import re
import subprocess
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
ID = re.compile(r"[a-z0-9]+(?:[.-][a-z0-9]+)*")


def local_path(root, value):
    candidate = PurePosixPath(value)
    try:
        resolved = (root / candidate).resolve()
    except (ValueError, OSError):
        return None
    if (candidate.is_absolute() or ".." in candidate.parts or "\\" in value
            or not resolved.is_relative_to(root.resolve())):
        return None
    return resolved if resolved.is_file() else None


def web_url(value):
    try:
        parts = urlsplit(value)
        return parts.scheme == "https" and bool(parts.hostname) and not parts.username and not parts.password
    except ValueError:
        return False


def validate(index, root=ROOT):
    problems = []
    sources = {}
    urls = set()
    for source in index["sources"]:
        uid = source["id"]
        url = source["url"]
        if not ID.fullmatch(uid) or uid in sources:
            problems.append(f"{uid}: invalid or duplicate source ID")
        sources[uid] = source
        if url in urls:
            problems.append(f"{uid}: duplicate source URL; reuse the existing reference")
        urls.add(url)
        path = None if web_url(url) else local_path(root, url)
        if not web_url(url) and path is None:
            problems.append(f"{uid}: source URL or repository path is unavailable")
        for link in source.get("references", []):
            if not web_url(link):
                problems.append(f"{uid}: invalid external reference")
        if len(source.get("references", [])) != len(set(source.get("references", []))):
            problems.append(f"{uid}: duplicate scan reference")
        if not source.get("revision") or not source.get("type"):
            problems.append(f"{uid}: revision or evidence type is missing")
    for uid, source in sources.items():
        work = source.get("work")
        if work and (work not in sources or sources[work]["type"] != "work"):
            problems.append(f"{uid}: unknown canonical work {work}")
    claims = {}
    for claim in index["claims"]:
        uid = claim["id"]
        if not ID.fullmatch(uid) or uid in claims:
            problems.append(f"{uid}: invalid or duplicate claim ID")
        claims[uid] = claim
    for uid, claim in claims.items():
        if not claim["sources"] or any(source not in sources for source in claim["sources"]):
            problems.append(f"{uid}: unknown or missing source link")
        if not all(claim.get(key) for key in ("population", "endpoint", "uncertainty", "counterevidence")):
            problems.append(f"{uid}: missing evidence scope")
        if any(counter not in claims or counter == uid for counter in claim.get("counterclaims", [])):
            problems.append(f"{uid}: unknown or self-referencing counterclaim")
        test = claim["repository_test"]
        if test["status"] == "missing":
            if not test.get("reason"):
                problems.append(f"{uid}: describe the missing test")
        elif test["status"] in {"related", "historical", "negative", "implemented"}:
            path = local_path(root, test.get("path", ""))
            if path is None or not test.get("anchor") or test["anchor"] not in path.read_text():
                problems.append(f"{uid}: stale test link or evidence anchor")
        else:
            problems.append(f"{uid}: invalid repository test status")
    for prompt in index["prompts"]:
        label = prompt["path"]
        path = local_path(root, label)
        if path is None:
            problems.append(f"{label}: indexed prompt file is unavailable")
        else:
            data = path.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            if digest != prompt["sha256"] or len(data.splitlines()) != prompt["rows"]:
                problems.append(f"{label}: prompt digest or row count changed")
        if prompt.get("source") and prompt["source"] not in sources:
            problems.append(f"{label}: unknown prompt source")
        if not all(prompt.get(key) for key in ("split", "redistribution", "origin")):
            problems.append(f"{label}: prompt provenance fields are missing")
    return problems


def check_inventory(index, root=ROOT):
    tracked = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z", "p", "lab/*.txt"])
    paths = {entry.decode() for entry in tracked.split(b"\0") if entry}
    indexed = [entry["path"] for entry in index["prompts"]]
    return ([f"{path}: tracked prompt file missing from the index" for path in sorted(paths - set(indexed))]
            + [f"{path}: index names an untracked prompt file" for path in sorted(set(indexed) - paths)]
            + (["duplicate prompt inventory entry"] if len(indexed) != len(set(indexed)) else []))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=ROOT / "research/source-index.json")
    args = parser.parse_args()
    index = json.loads(args.index.read_text())
    problems = validate(index) + check_inventory(index)
    print(json.dumps({"index": index, "discrepancies": problems}, indent=2, ensure_ascii=False))
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
