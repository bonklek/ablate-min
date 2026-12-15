#!/usr/bin/env python3
"""Compare the current weight board with pinned tags and offline GitHub asset metadata."""

import argparse
import hashlib
import io
import json
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TAG = r"v\d+\.\d+\.\d+"
CONTRACT = ("override_digest", "fetch_digest", "smoke_manifest", "offline_exit",
            "flat_saves", "evidence_line", "three_representations")
PLANKS = ("artifact", "coverage", "efficacy")


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def sha(data):
    return hashlib.sha256(data).hexdigest()


def division(size):
    if size < 600:
        return "under 600"
    start = size // 200 * 200
    return f"{start}-{start + 199}"


def read_zip(artifact):
    if not zipfile.is_zipfile(io.BytesIO(artifact)):
        return None
    try:
        with zipfile.ZipFile(io.BytesIO(artifact)) as archive:
            return archive.read("__main__.py")
    except (KeyError, zipfile.BadZipFile):
        return None


def asset_status(size, digest, asset):
    if asset is None:
        return "unverifiable"
    if asset == {}:
        return "missing"
    if asset.get("size") != size and isinstance(asset.get("size"), int):
        return "mismatching"
    asset_digest = asset.get("digest") or ""
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", asset_digest) or asset.get("size") is None:
        return "unverifiable"
    return "matching" if asset_digest == f"sha256:{digest}" else "mismatching"


def eligible(row):
    return row["tag_status"] == "pinned" and row["zip"] and all(
        row["contract"].get(requirement) == "verified" for requirement in CONTRACT
    )


def preferred(left, right):
    """Return the preferred tag, or None when the planks cannot be ordered."""
    left_scores = [left["planks"].get(key) for key in PLANKS]
    right_scores = [right["planks"].get(key) for key in PLANKS]
    if None in left_scores + right_scores:
        return None
    if left_scores == right_scores:
        return (left if left["tag_bytes"] <= right["tag_bytes"] else right)["tag"]
    if all(a >= b for a, b in zip(left_scores, right_scores)):
        return left["tag"]
    if all(a <= b for a, b in zip(left_scores, right_scores)):
        return right["tag"]
    return None


def compare_board(root, rows):
    contents = (root / "WEIGHTCLASSES.md").read_text().split("## Census of every tag", 1)
    titles = {}
    problems = []
    by_tag = {row["tag"]: row for row in rows}
    for match in re.finditer(
        rf"^\| (under 600|\d+-\d+) \| (vacant|{TAG}) \| ([\d,]+|-) \| "
        rf"({TAG}), ([\d,]+) B, `(divisions/[\w-]+\.py)` \|", contents[0], re.M
    ):
        weight, title, declared_bytes, legacy, legacy_bytes, copy = match.groups()
        if weight in titles:
            problems.append(f"{weight}: duplicate board title row")
        titles[weight] = title
        candidates = [row for row in rows if row["division"] == weight and eligible(row)]
        if title == "vacant" and candidates:
            problems.append(f"{weight}: review vacant title against eligible tags")
        if title != "vacant":
            winner = by_tag.get(title)
            if (winner not in candidates or winner["tag_bytes"] != int(declared_bytes.replace(",", ""))):
                problems.append(f"{weight}: {title} fails the title requirements or declared byte count")
            else:
                for challenger in candidates:
                    if challenger != winner and preferred(winner, challenger) != title:
                        problems.append(f"{weight}: owner review required for {title} versus {challenger['tag']}")
        legacy_row = by_tag.get(legacy)
        copy_path = root / copy
        if (legacy_row is None or legacy_row["division"] != weight
                or legacy_row["tag_bytes"] != int(legacy_bytes.replace(",", ""))
                or not copy_path.is_file() or sha(copy_path.read_bytes()) != legacy_row["tag_sha256"]):
            problems.append(f"{weight}: restore {copy} from the pinned legacy artifact {legacy}")
    if len(contents) != 2:
        problems.append("WEIGHTCLASSES.md: tag census heading missing")
    else:
        census = dict(re.findall(rf"({TAG}) ([\d,]+)", contents[1].split("## ", 1)[0]))
        actual = {row["tag"]: str(row["tag_bytes"]) for row in rows}
        if {tag: count.replace(",", "") for tag, count in census.items()} != actual:
            problems.append("WEIGHTCLASSES.md: census differs from pinned tag bytes")
    for weight in sorted({row["division"] for row in rows} - titles.keys()):
        problems.append(f"{weight}: no board row for tagged artifacts")
    legacy_paths = set(re.findall(r"`(divisions/[\w-]+\.py)`", contents[0]))
    actual_paths = {path.relative_to(root).as_posix() for path in (root / "divisions").glob("*.py")}
    if legacy_paths != actual_paths or len(titles) != len(actual_paths):
        problems.append("WEIGHTCLASSES.md: review missing or unparsed legacy rows and division copies")
    return titles, problems


def audit(root, fixture):
    rows = []
    problems = []
    local_tags = set(git(root, "tag", "--list").decode().splitlines())
    pinned = set(fixture["tags"])
    if local_tags - pinned:
        problems.append(f"review unindexed local tags: {', '.join(sorted(local_tags - pinned))}")
    for tag in sorted(pinned, key=lambda item: tuple(map(int, item[1:].split(".")))):
        ref = fixture["tags"][tag]
        if tag not in local_tags or git(root, "rev-parse", f"refs/tags/{tag}^{{commit}}").decode().strip() != ref:
            problems.append(f"{tag}: fetch or inspect the pinned tag commit {ref}")
            continue
        artifact = git(root, "show", f"{ref}:ablate.py")
        digest = sha(artifact)
        asset = fixture["assets"].get(tag)
        status = asset_status(len(artifact), digest, asset)
        if status in ("mismatching", "unverifiable"):
            problems.append(f"{tag}: {status} release asset; keep gate attribution scoped to exact bytes")
        evidence = fixture["evidence"].get(tag, {})
        contract = {key: evidence.get("contract", {}).get(key, "unverified") for key in CONTRACT}
        member = read_zip(artifact)
        if contract["three_representations"] == "verified":
            plain = git(root, "show", f"{ref}:ablate_min.py")
            walkthrough = git(root, "show", f"{ref}:ablate_walkthrough.py")
            if member != plain or not walkthrough.strip():
                contract["three_representations"] = "mismatching"
                problems.append(f"{tag}: published representations disagree")
        row = {"tag": tag, "tag_status": "pinned", "tag_commit": ref, "tag_bytes": len(artifact),
               "tag_sha256": digest, "zip": member is not None, "division": division(len(artifact)),
               "asset_status": status, "asset": asset, "contract": contract,
               "planks": evidence.get("planks", {}), "tag_evidence": evidence.get("source")}
        row["title_eligible"] = eligible(row)
        attribution = fixture.get("asset_attribution", {}).get(tag)
        if attribution is not None:
            old_artifact = git(root, "show", f"{attribution['commit']}:ablate.py")
            source_digest = f"sha256:{sha(old_artifact)}"
            row["asset_attribution"] = dict(attribution, artifact_commit_matches_metadata=(
                bool(asset) and source_digest == asset.get("digest") and len(old_artifact) == asset.get("size")
            ))
            if not row["asset_attribution"]["artifact_commit_matches_metadata"]:
                problems.append(f"{tag}: inspect detached release download attribution")
            if attribution["gate_status"] != "verified":
                problems.append(f"{tag}: locate gate evidence tied to the downloaded artifact digest")
        rows.append(row)
    titles, conflicts = compare_board(root, rows)
    return {"metadata_as_of": fixture["retrieved"], "titles": titles, "tags": rows,
            "board_conflicts": conflicts, "review": problems}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, default=ROOT / "research/release-metadata.json")
    parser.add_argument("--strict", action="store_true", help="also exit 1 for unresolved metadata or gate attribution")
    args = parser.parse_args()
    report = audit(ROOT, json.loads(args.metadata.read_text()))
    print(json.dumps(report, indent=2))
    return int(bool(report["board_conflicts"] or (args.strict and report["review"])))


if __name__ == "__main__":
    raise SystemExit(main())
