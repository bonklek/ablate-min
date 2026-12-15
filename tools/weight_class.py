"""Classify a file without executing it. Use --history with GitHub release JSON."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

NAMES = ("Featherweight", "Lightweight", "Welterweight", "Middleweight",
         "Light Heavyweight", "Heavyweight")


def weight_class(size):
    if size < 1:
        raise ValueError("empty artifact")
    if size < 600:
        return NAMES[0], "<600"
    lower = size // 200 * 200
    name = NAMES[min(lower // 200 - 2, len(NAMES) - 1)]
    return name, f"{lower}–{lower + 199}"


def history(releases):
    """Prefer the downloadable file. Retain both sizes if the tag differs."""
    rows = []
    for release in releases:
        tag = release["tag_name"]
        if release.get("draft") or not re.fullmatch(r"v\d+\.\d+\.\d+", tag):
            continue
        data = subprocess.check_output(["git", "show", f"refs/tags/{tag}:ablate.py"])
        asset = next((a for a in release["assets"] if a["name"] == "ablate.py"), None)
        size = asset["size"] if asset else len(data)
        source = "tag only"
        if asset:
            matches = asset.get("digest") == "sha256:" + hashlib.sha256(data).hexdigest()
            source = "asset unverified"
            if asset.get("digest"):
                source = "asset matches tag" if matches and size == len(data) else "asset differs"
        name, band = weight_class(size)
        version = tuple(map(int, tag[1:].split(".")))
        rows.append((size, version, f"| {name} | {band} | [{tag}]({release['html_url']}) | "
                     f"{size} | {len(data)} | {source} |"))
    if not rows:
        raise ValueError("no versioned releases found")
    return "\n".join(row for _, _, row in sorted(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, default=Path("ablate.py"))
    parser.add_argument("--history", action="store_true", help="read GitHub releases from stdin")
    args = parser.parse_args()
    if args.history:
        pages = json.load(sys.stdin)
        print(history(item for page in pages for item in page))
    else:
        size = args.file.stat().st_size
        name, band = weight_class(size)
        print(f"{name} | {band} B | {size} B")
