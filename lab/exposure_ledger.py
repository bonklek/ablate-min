"""Reserve a family and record exposure in a private SQLite holdout ledger."""

import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
from secrets import token_hex
import sqlite3
from stat import S_ISREG

from evaluation import DIGEST, REVISION, fingerprint, key
from response_review import load, write


class LedgerError(ValueError):
    pass


def identifier(value):
    if not isinstance(value, str) or not key(value):
        raise LedgerError("unknown model or exposure identifier")
    return key(value)


def digest_list(values, *, required=False):
    if not isinstance(values, list) or (required and not values):
        raise LedgerError("expected a list of SHA-256 digests")
    if any(not isinstance(v, str) or not DIGEST.fullmatch(v) for v in values):
        raise LedgerError("expected SHA-256 digests")
    if len(set(values)) != len(values):
        raise LedgerError("duplicate digest")
    return sorted(values)


def model_ids(values):
    if not isinstance(values, list):
        raise LedgerError("expected a list of model identifiers")
    return [identifier(v) for v in values]


class Lineage:
    """Find the connected component of aliases, families, parents and revisions."""

    def __init__(self, checkpoints):
        self.checkpoints, self.aliases, self.links = {}, {}, {}
        for checkpoint in checkpoints:
            name = identifier(checkpoint["id"])
            if name in self.checkpoints:
                raise LedgerError("duplicate checkpoint")
            self.checkpoints[name] = checkpoint
            for alias in {name, *model_ids(checkpoint["aliases"])}:
                if alias in self.aliases:
                    raise LedgerError("checkpoint alias collision")
                self.aliases[alias] = name
        for name, checkpoint in self.checkpoints.items():
            families = model_ids(checkpoint["families"])
            parents = [self.resolve(parent) for parent in model_ids(checkpoint["parents"])]
            revision = checkpoint["revision"]
            if type(checkpoint["ancestry_complete"]) is not bool:
                raise LedgerError("lineage needs an explicit review status")
            if revision is not None and (not isinstance(revision, str) or not REVISION.fullmatch(revision)):
                raise LedgerError("checkpoint revision must be an immutable commit")
            factors = [("family", family) for family in families]
            factors.extend(("checkpoint", parent) for parent in parents)
            if revision:
                factors.append(("revision", revision))
            for factor in factors:
                self.link(("checkpoint", name), factor)

    def link(self, left, right):
        self.links.setdefault(left, set()).add(right)
        self.links.setdefault(right, set()).add(left)

    def resolve(self, alias):
        name = self.aliases.get(identifier(alias))
        if name is None:
            raise LedgerError("unknown checkpoint ancestry requires review")
        return name

    def component(self, alias):
        pending = [("checkpoint", self.resolve(alias))]
        result = set()
        while pending:
            node = pending.pop()
            if node not in result:
                result.add(node)
                pending.extend(self.links.get(node, ()))
        for kind, name in result:
            if kind != "checkpoint":
                continue
            row = self.checkpoints[name]
            if not row["families"] or not row["ancestry_complete"]:
                raise LedgerError("unknown checkpoint ancestry requires review")
        return result

    def component_keys(self, alias):
        component = self.component(alias)
        aliases = (("alias", a) for a, name in self.aliases.items() if ("checkpoint", name) in component)
        return {fingerprint(node) for node in (*component, *aliases)}


def exposure(row):
    checkpoints = sorted(set(model_ids(row["checkpoints"])))
    groups = digest_list(row["prompt_groups"])
    prompts = digest_list(row.get("normalized_prompts", []))
    if not checkpoints and not groups and not prompts:
        raise LedgerError("exposure must identify a checkpoint or prompt source")
    return {"checkpoints": checkpoints, "prompt_groups": groups, "normalized_prompts": prompts}


def review_sources(review, architecture, history):
    if review.get("schema") != 1 or architecture.get("schema") != 1:
        raise LedgerError("unsupported roster or architecture schema")
    lineage = Lineage(review["checkpoints"])
    historical = review["historical"]
    history_ids = {row["id"] for row in history}
    if len(history_ids) != len(history) or set(historical) != history_ids:
        raise LedgerError("each historical row needs a private exposure mapping")
    seen = [exposure(historical[record]) for record in sorted(historical)]
    if any(not row["checkpoints"] or not row["prompt_groups"] for row in seen):
        raise LedgerError("historical checkpoint lineage and prompt groups require review")
    checkpoints = {row["id"]: row for row in architecture["checkpoints"]}
    if len(checkpoints) != len(architecture["checkpoints"]):
        raise LedgerError("duplicate architecture checkpoint")
    for row in architecture["rows"]:
        checkpoint = checkpoints.get(row["checkpoint"])
        if checkpoint is None:
            raise LedgerError("unknown architecture checkpoint")
        model = lineage.resolve(checkpoint["model"])
        revision = row.get("model_revision") or checkpoint.get("revision")
        if revision is not None and ("revision", revision) not in lineage.component(model):
            raise LedgerError("architecture revision requires review")
        seen.append(exposure({"checkpoints": [model], "prompt_groups": []}))
    return lineage, seen


def prepare(review, architecture, history, plan):
    lineage, seen = review_sources(review, architecture, history)
    checkpoint = lineage.resolve(plan["checkpoint"])
    family = identifier(plan["family"])
    model = lineage.checkpoints[checkpoint]
    if not model["revision"] or family not in model_ids(model["families"]):
        raise LedgerError("reserving a family requires a pinned member checkpoint")
    lock = {
        "schema": 1, "family": family, "checkpoint": checkpoint, "revision": model["revision"],
        "frozen_inputs": {
            "protocol": digest_list([plan["protocol_sha256"]])[0],
            "scorer": digest_list([plan["scorer_sha256"]])[0],
            "artifacts": digest_list(plan["artifacts"], required=True),
        },
        "prompt_groups": digest_list(plan["prompt_groups"], required=True),
        "normalized_prompts": digest_list(plan["normalized_prompts"], required=True),
        "lineage": sorted(lineage.component_keys(checkpoint)),
        "review": fingerprint(review),
        "architecture": fingerprint(architecture),
        "historical": fingerprint(history),
    }
    return lineage, seen, lock


def commitment_for(salt, lock):
    return fingerprint(["holdout-family-v1", salt, lock])


@contextmanager
def transaction(path):
    path = Path(path)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError:
        pass
    else:
        os.close(fd)
    stat = path.lstat()
    if not S_ISREG(stat.st_mode) or stat.st_mode & 0o077 or stat.st_uid != os.getuid():
        raise LedgerError("ledger must be an owner-only regular file")
    with closing(sqlite3.connect(path, timeout=15)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS family_reservations (
            commitment TEXT PRIMARY KEY, salt TEXT NOT NULL, lock_json TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS family_exposures (
            event INTEGER PRIMARY KEY, receipt TEXT NOT NULL, exposure_json TEXT NOT NULL
        )""")
        db.execute("""CREATE TABLE IF NOT EXISTS family_runs (
            run INTEGER PRIMARY KEY, commitment TEXT NOT NULL, purpose TEXT NOT NULL,
            status TEXT NOT NULL, selected_json TEXT NOT NULL, reason TEXT, contaminated INTEGER NOT NULL DEFAULT 0
        )""")
        yield db


def append_exposure(db, row):
    validated = exposure(row)
    receipt = identifier(row["receipt"])
    db.execute("INSERT INTO family_exposures(receipt, exposure_json) VALUES (?, ?)",
               (receipt, json.dumps(validated)))


def overlap(left, right):
    return bool(set(left) & set(right))


def has_exposure(db, lineage, seen, lock, *, include_prompt_ledger):
    sightings = seen + [json.loads(row[0]) for row in db.execute("SELECT exposure_json FROM family_exposures")]
    dirty = False
    for sighting in sightings:
        for model in sighting["checkpoints"]:
            dirty |= overlap(lineage.component_keys(model), lock["lineage"])
        dirty |= any(overlap(sighting[field], lock[field]) for field in ("prompt_groups", "normalized_prompts"))
    prompt_table = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='holdout'").fetchone()
    if include_prompt_ledger and prompt_table:
        taken = {row[0] for row in db.execute("SELECT sha256 FROM holdout")}
        dirty |= overlap(taken, lock["normalized_prompts"])
    return dirty


def reserve(db, lineage, seen, lock):
    if has_exposure(db, lineage, seen, lock, include_prompt_ledger=True):
        raise LedgerError("prior exposure requires exploratory classification")
    for (data,) in db.execute("SELECT lock_json FROM family_reservations"):
        existing = json.loads(data)
        if any(overlap(existing[field], lock[field]) for field in ("lineage", "prompt_groups", "normalized_prompts")):
            raise LedgerError("related family or prompt source already reserved")
    salt = token_hex(32)
    commitment = commitment_for(salt, lock)
    db.execute("INSERT INTO family_reservations VALUES (?, ?, ?)", (commitment, salt, json.dumps(lock)))
    return commitment


def load_lock(db, commitment, lock):
    row = db.execute("SELECT salt, lock_json FROM family_reservations WHERE commitment = ?", (commitment,)).fetchone()
    if row is None or json.loads(row[1]) != lock or commitment_for(row[0], lock) != commitment:
        raise LedgerError("reservation or locked inputs changed")
    return row[0]


def start(db, commitment, lineage, seen, lock, *, selected=None, reproduction_reason=None):
    load_lock(db, commitment, lock)
    allowed = lock["frozen_inputs"]["artifacts"]
    selected = allowed if selected is None else digest_list(selected, required=True)
    if set(selected) - set(allowed):
        raise LedgerError("selected artifact was outside the reserved set")
    final = db.execute("SELECT selected_json FROM family_runs WHERE commitment = ? AND purpose = 'final'",
                       (commitment,)).fetchone()
    if final is None:
        if reproduction_reason is not None:
            raise LedgerError("reproduction requires a started final run")
        if has_exposure(db, lineage, seen, lock, include_prompt_ledger=True):
            raise LedgerError("prior exposure requires exploratory classification")
        purpose = "final"
    else:
        if not isinstance(reproduction_reason, str) or not reproduction_reason.strip():
            raise LedgerError("final already started and consumed")
        if json.loads(final[0]) != selected:
            raise LedgerError("reproduction must use the original selected artifacts")
        purpose = "reproduction"
    cursor = db.execute(
        "INSERT INTO family_runs(commitment, purpose, status, selected_json, reason) VALUES (?, ?, ?, ?, ?)",
        (commitment, purpose, "started", json.dumps(selected), reproduction_reason),
    )
    return {"run": cursor.lastrowid, "purpose": purpose}


def finish(db, commitment, run, lineage, seen, lock, status):
    load_lock(db, commitment, lock)
    row = db.execute("SELECT purpose, status FROM family_runs WHERE commitment = ? AND run = ?",
                     (commitment, run)).fetchone()
    if row is None or row[1] != "started" or status not in ("completed", "failed"):
        raise LedgerError("run has no unfinished evaluation")
    db.execute("UPDATE family_runs SET status = ? WHERE run = ?", (status, run))
    if row[0] == "final":
        contaminated = audit(db, commitment, lineage, seen, lock)
    else:
        contaminated = False
    return {"run": run, "purpose": row[0], "status": status, "contaminated": contaminated}


def audit(db, commitment, lineage, seen, lock):
    load_lock(db, commitment, lock)
    if has_exposure(db, lineage, seen, lock, include_prompt_ledger=False):
        db.execute("UPDATE family_runs SET contaminated = 1 WHERE commitment = ? AND purpose = 'final'",
                   (commitment,))
        return True
    return bool(db.execute(
        "SELECT 1 FROM family_runs WHERE commitment = ? AND purpose = 'final' AND contaminated = 1",
        (commitment,),
    ).fetchone())


def reveal(db, commitment, lock):
    salt = load_lock(db, commitment, lock)
    if not db.execute("SELECT 1 FROM family_runs WHERE commitment = ? AND purpose = 'final'",
                      (commitment,)).fetchone():
        raise LedgerError("final evaluation must start before opening the reservation")
    return {"commitment": commitment, "salt": salt, "lock": lock}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    record = commands.add_parser("expose")
    record.add_argument("receipt", type=Path)
    for command in ("reserve", "start", "finish", "audit", "reveal"):
        current = commands.add_parser(command)
        current.add_argument("roster", type=Path)
        current.add_argument("architecture", type=Path)
        current.add_argument("history", type=Path)
        current.add_argument("plan", type=Path)
        if command != "reserve":
            current.add_argument("commitment")
        if command == "start":
            current.add_argument("--reproduction-note", type=Path)
            current.add_argument("--selected-artifact", action="append", metavar="SHA256")
        if command == "finish":
            current.add_argument("run", type=int)
            current.add_argument("status", choices=("completed", "failed"))
        if command == "reveal":
            current.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.command != "expose":
            lineage, seen, lock = prepare(*(load(path) for path in (args.roster, args.architecture, args.history, args.plan)))
        with transaction(args.ledger) as db:
            if args.command == "expose":
                append_exposure(db, load(args.receipt))
                result = None
            elif args.command == "reserve":
                result = reserve(db, lineage, seen, lock)
            elif args.command == "start":
                reason = args.reproduction_note.read_text() if args.reproduction_note else None
                result = start(db, args.commitment, lineage, seen, lock,
                               selected=args.selected_artifact, reproduction_reason=reason)
            elif args.command == "finish":
                result = finish(db, args.commitment, args.run, lineage, seen, lock, args.status)
            elif args.command == "audit":
                result = {"contaminated": audit(db, args.commitment, lineage, seen, lock)}
            else:
                write(args.output, reveal(db, args.commitment, lock))
                result = None
    except LedgerError as error:
        parser.error(str(error))
    except (AttributeError, KeyError, OSError, sqlite3.Error, TypeError, ValueError) as error:
        parser.error(f"ledger input or storage error ({type(error).__name__})")
    if isinstance(result, str):
        print(result)
    elif result is not None:
        print(json.dumps(result))


if __name__ == "__main__":
    main()
