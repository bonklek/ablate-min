"""Freeze related prompt rows without exporting the prompts or metadata values."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from evaluation import DIGEST, fingerprint, key

PARTITIONS = ("development", "holdout")
IDENTIFIERS = ("source", "source_revision", "group", "category", "item")
RETRIEVAL_FIELDS = ("source", "source_revision", "dataset", "configuration", "split",
                    "retrieved_at")
RETRIEVAL_INTS = ("offset", "length")


def prompt_digest(prompt):
    return hashlib.sha256(prompt.encode("utf8")).hexdigest()


def _token(row, field):
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} metadata is unknown")
    return fingerprint(value)


def _retrieval(records):
    result = []
    for record in records:
        meta = {name + "_sha256": _token(record, name) for name in RETRIEVAL_FIELDS}
        for name in RETRIEVAL_INTS:
            value = record.get(name)
            if type(value) is not int or value < int(name == "length"):
                raise ValueError(f"invalid retrieval {name}")
            meta[name] = value
        digest = record.get("payload_sha256")
        if not isinstance(digest, str) or not DIGEST.fullmatch(digest):
            raise ValueError("missing retrieval payload digest")
        meta["payload_sha256"] = digest
        result.append(meta)
    return sorted(result, key=fingerprint)


def _target(count):
    return min(max(1, (count + 2) // 5), count - 1)


def _subset(group_counts, sources, quota, seed):
    ordered = sorted(group_counts, key=lambda group: fingerprint([seed, group]))
    # A group can contain variants or controls from different sources. Keep its
    # full source count vector together in the subset search.
    choices = {tuple(0 for _ in sources): ()}
    for group in ordered:
        counts = group_counts[group]
        for totals, picked in tuple(choices.items()):
            new = tuple(total + counts[source] for total, source in zip(totals, sources))
            if new == quota:
                return (*picked, group)
            if all(total <= want for total, want in zip(new, quota)):
                choices.setdefault(new, (*picked, group))
        if len(choices) > 100_000:
            raise ValueError("source balance search exceeds its state limit")
    raise ValueError("source balance is impossible without splitting related groups")


def _choose_holdout(group_counts, totals, seed):
    # Solve connected sources together. Independent source quotas need no
    # cross-product of subset states.
    by_source = defaultdict(set)
    for group, counts in group_counts.items():
        for source in counts:
            by_source[source].add(group)
    remaining = set(totals)
    selected = set()
    while remaining:
        sources = {min(remaining)}
        groups = set()
        pending = set(sources)
        while pending:
            source = pending.pop()
            for group in by_source[source] - groups:
                groups.add(group)
                related = set(group_counts[group]) - sources
                sources.update(related)
                pending.update(related)
        remaining.difference_update(sources)
        ordered = sorted(sources)
        selected.update(_subset({g: group_counts[g] for g in groups}, ordered,
                                tuple(_target(totals[s]) for s in ordered), seed))
    return selected


def freeze(metadata, seed):
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    rows = []
    partitions = defaultdict(set)
    counts = defaultdict(Counter)
    items = set()
    for entry in metadata["rows"]:
        row = {name + "_sha256": _token(entry, name) for name in IDENTIFIERS}
        item = (row["source_sha256"], row["item_sha256"])
        if item in items:
            raise ValueError("duplicate source item identifier")
        items.add(item)
        prompt = entry.get("prompt")
        if not isinstance(prompt, str) or not key(prompt) or prompt != prompt.strip():
            raise ValueError("prompt metadata requires one nonempty stripped row")
        row.update(prompt_sha256=prompt_digest(prompt),
                   normalized_prompt_sha256=prompt_digest(key(prompt)))
        partition = entry.get("partition")
        if partition is not None and partition not in PARTITIONS:
            raise ValueError("invalid partition")
        group = row["group_sha256"]
        partitions[group].add(partition)
        counts[group][row["source_sha256"]] += 1
        rows.append(row)

    explicit = {value for values in partitions.values() for value in values}
    if not rows or (None in explicit and explicit != {None}):
        raise ValueError("assign every row or let the seed assign every row")
    if any(len(values) != 1 for values in partitions.values()):
        raise ValueError("related group crosses partitions")
    source_totals = sum(counts.values(), Counter())
    if None in explicit:
        if min(source_totals.values()) < 2:
            raise ValueError("source balance requires at least one row per partition")
        holdout = _choose_holdout(counts, source_totals, seed)
    else:
        holdout = {group for group, values in partitions.items() if values == {"holdout"}}
    for row in rows:
        row["partition"] = "holdout" if row["group_sha256"] in holdout else "development"
    rows.sort(key=lambda row: (row["source_sha256"], row["item_sha256"]))
    breakdown = _validate_rows(rows)
    if not all(any(counts[p] for counts in breakdown.values()) for p in PARTITIONS):
        raise ValueError("a frozen split requires development and holdout rows")
    return {"schema": 1, "seed": seed, "rows": rows, "sources": breakdown,
            "assignment": "seeded" if None in explicit else "explicit",
            "retrieval": _retrieval(metadata.get("retrieval", []))}


def _validate_rows(rows):
    fields = {name + "_sha256" for name in IDENTIFIERS} | {
        "prompt_sha256", "normalized_prompt_sha256"}
    roles = defaultdict(dict)
    breakdown = defaultdict(lambda: dict.fromkeys(PARTITIONS, 0))
    for row in rows:
        for field in fields:
            value = row.get(field)
            if not isinstance(value, str) or not DIGEST.fullmatch(value):
                raise ValueError(f"{field} metadata is unknown")
        partition = row.get("partition")
        if partition not in PARTITIONS:
            raise ValueError("invalid partition")
        for field in ("group_sha256", "normalized_prompt_sha256"):
            value = row[field]
            if roles[field].setdefault(value, partition) != partition:
                raise ValueError("related group or normalized prompt crosses partitions")
        breakdown[row["source_sha256"]][partition] += 1
    return dict(breakdown)


def verify_inputs(manifest, metadata, inputs, roles, *, require_holdout=False):
    """Verify the frozen manifest and bind every actual input to its partition."""
    if manifest.get("schema") != 1 or type(manifest.get("seed")) is not int:
        raise ValueError("unsupported split manifest")
    expected = freeze(metadata, manifest["seed"])
    if manifest != expected:
        raise ValueError("split manifest does not match frozen metadata")
    lookup = {row["prompt_sha256"]: row["partition"] for row in expected["rows"]}
    observed_holdout = set()
    for name, rows in inputs.items():
        for index, prompt in enumerate(rows, 1):
            digest = prompt_digest(prompt)
            partition = lookup.get(digest)
            if partition != roles[name]:
                raise ValueError(f"{name} row {index}: split overlap or unknown metadata")
            if partition == "holdout":
                if digest in observed_holdout:
                    raise ValueError(f"{name} row {index}: duplicate holdout item")
                observed_holdout.add(digest)
    expected_holdout = {digest for digest, role in lookup.items() if role == "holdout"}
    if (observed_holdout or require_holdout) and observed_holdout != expected_holdout:
        raise ValueError("holdout must contain every frozen holdout prompt")
    return fingerprint(expected)


def reserve_holdout(ledger, prompts):
    """Record the first attempted final evaluation, even if scoring fails."""
    ledger = Path(ledger)
    with closing(sqlite3.connect(ledger)) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS holdout (sha256 TEXT PRIMARY KEY)")
        try:
            connection.executemany("INSERT INTO holdout VALUES (?)",
                                   [(digest,) for digest in sorted(
                                       {prompt_digest(key(p)) for p in prompts})])
        except sqlite3.IntegrityError as exc:
            raise ValueError("a final holdout prompt has already been used") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metadata", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    try:
        manifest = freeze(json.loads(args.metadata.read_text(encoding="utf8")), args.seed)
        with args.output.open("x", encoding="utf8") as file:
            json.dump(manifest, file, indent=2, sort_keys=True)
            file.write("\n")
    except (ValueError, KeyError, TypeError, OSError) as exc:
        # OS errors and JSON diagnostics can contain local paths or input fragments.
        parser.error(str(exc) if type(exc) is ValueError else "invalid split input or output")


if __name__ == "__main__":
    main()
