"""Synthetic checks for family reservations and private exposure records."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest

from exposure_ledger import LedgerError, append_exposure, audit, commitment_for, finish, prepare, reserve, reveal, start
from exposure_ledger import transaction
from split_manifest import prompt_digest, reserve_holdout


def checkpoint(name, family, revision, *, aliases=None, parents=None, complete=True):
    return {
        "id": name, "families": [family], "revision": revision * 40,
        "aliases": aliases or [], "parents": parents or [], "ancestry_complete": complete,
    }


def documents():
    roster = {"schema": 1, "checkpoints": [
        checkpoint("target", "seed", "a", aliases=["example/target"]),
        checkpoint("sibling", "seed", "b", aliases=["example/sibling"]),
        checkpoint("mirror", "mirror", "a", aliases=["example/mirror"]),
        checkpoint("quantized", "other", "c", parents=["mirror"]),
        checkpoint("historical", "checked", "d", aliases=["example/historical"]),
    ], "historical": {"prior-run": {"checkpoints": ["historical"], "prompt_groups": ["1" * 64]}}}
    architecture = {"schema": 1, "checkpoints": [
        {"id": "current", "model": "example/historical", "revision": None},
    ], "rows": [{"id": "probe", "checkpoint": "current"}]}
    history = [{"id": "prior-run"}]
    plan = {
        "checkpoint": "target", "family": "seed", "protocol_sha256": "a" * 64,
        "scorer_sha256": "b" * 64, "artifacts": ["c" * 64],
        "prompt_groups": ["2" * 64], "normalized_prompts": ["3" * 64],
    }
    return roster, architecture, history, plan


class ExposureLedgerTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "ledger.sqlite"
        self.roster, self.architecture, self.history, self.plan = documents()

    def prepare(self):
        return prepare(self.roster, self.architecture, self.history, self.plan)

    def test_alias_collision_and_unknown_ancestry(self):
        conflicting = deepcopy(self.roster)
        conflicting["checkpoints"][1]["aliases"].append("EXAMPLE/TARGET")
        with self.assertRaisesRegex(LedgerError, "alias collision"):
            prepare(conflicting, self.architecture, self.history, self.plan)
        self.roster["checkpoints"][1]["ancestry_complete"] = False
        with self.assertRaisesRegex(LedgerError, "unknown checkpoint ancestry"):
            self.prepare()

    def test_historical_and_architecture_cross_checks(self):
        self.roster["historical"]["prior-run"]["checkpoints"] = ["example/sibling"]
        with self.assertRaisesRegex(LedgerError, "prior exposure"), transaction(self.path) as db:
            reserve(db, *self.prepare())
        self.roster["historical"]["prior-run"]["checkpoints"] = ["historical"]
        self.architecture["checkpoints"][0]["model"] = "example/mirror"
        with self.assertRaisesRegex(LedgerError, "prior exposure"), transaction(self.path) as db:
            reserve(db, *self.prepare())
        self.roster["historical"] = {}
        with self.assertRaisesRegex(LedgerError, "historical row"):
            self.prepare()

    def test_common_base_revision_and_quantized_derivative(self):
        with transaction(self.path) as db:
            append_exposure(db, {"checkpoints": ["quantized"], "prompt_groups": [], "receipt": "probe"})
        with self.assertRaisesRegex(LedgerError, "prior exposure"), transaction(self.path) as db:
            reserve(db, *self.prepare())

    def test_prompt_relatives_and_shared_prompt_ledger(self):
        self.plan["prompt_groups"] = ["1" * 64]
        with self.assertRaisesRegex(LedgerError, "prior exposure"), transaction(self.path) as db:
            reserve(db, *self.prepare())
        self.plan["prompt_groups"] = ["2" * 64]
        self.plan["normalized_prompts"] = [prompt_digest("used synthetic row")]
        with transaction(self.path):
            pass
        reserve_holdout(self.path, ["Used synthetic row"])
        with self.assertRaisesRegex(LedgerError, "prior exposure"), transaction(self.path) as db:
            reserve(db, *self.prepare())

    def test_concurrent_reservation_is_exclusive(self):
        lineage, seen, lock = self.prepare()
        barrier = Barrier(2)

        def attempt():
            barrier.wait()
            try:
                with transaction(self.path) as db:
                    return reserve(db, lineage, seen, lock)
            except LedgerError as error:
                self.assertIn("already reserved", str(error))
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: attempt(), range(2)))
        self.assertEqual(sum(result is not None for result in results), 1)
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)

    def test_interruption_consumes_final_and_changed_artifacts_block_reproduction(self):
        lineage, seen, lock = self.prepare()
        with transaction(self.path) as db:
            commitment = reserve(db, lineage, seen, lock)
            self.assertEqual(len(commitment), 64)
            with self.assertRaisesRegex(LedgerError, "must start"):
                reveal(db, commitment, lock)
        with transaction(self.path) as db:
            first = start(db, commitment, lineage, seen, lock)
        self.assertEqual(first["purpose"], "final")
        with transaction(self.path) as db:
            with self.assertRaisesRegex(LedgerError, "consumed"):
                start(db, commitment, lineage, seen, lock)
            opened = reveal(db, commitment, lock)
            self.assertEqual(commitment_for(opened["salt"], opened["lock"]), commitment)
        self.plan["artifacts"] = ["d" * 64]
        with self.assertRaisesRegex(LedgerError, "locked inputs changed"), transaction(self.path) as db:
            start(db, commitment, *self.prepare(), reproduction_reason="interrupted")
        with transaction(self.path) as db:
            rerun = start(db, commitment, lineage, seen, lock, reproduction_reason="interrupted")
            self.assertEqual(rerun["purpose"], "reproduction")
            self.assertEqual(finish(db, commitment, rerun["run"], lineage, seen, lock, "completed"),
                             {"run": rerun["run"], "purpose": "reproduction", "status": "completed",
                              "contaminated": False})

    def test_reproduction_requires_same_selection_from_reserved_artifact_set(self):
        self.plan["artifacts"] = ["c" * 64, "d" * 64]
        lineage, seen, lock = self.prepare()
        with transaction(self.path) as db:
            commitment = reserve(db, lineage, seen, lock)
        with transaction(self.path) as db:
            with self.assertRaisesRegex(LedgerError, "outside the reserved set"):
                start(db, commitment, lineage, seen, lock, selected=["e" * 64])
            start(db, commitment, lineage, seen, lock, selected=["c" * 64])
        with transaction(self.path) as db:
            with self.assertRaisesRegex(LedgerError, "original selected artifacts"):
                start(db, commitment, lineage, seen, lock, selected=["d" * 64], reproduction_reason="repeat")
            result = start(db, commitment, lineage, seen, lock, selected=["c" * 64], reproduction_reason="repeat")
            self.assertEqual(result["purpose"], "reproduction")

    def test_exposure_after_reservation_blocks_start(self):
        lineage, seen, lock = self.prepare()
        with transaction(self.path) as db:
            commitment = reserve(db, lineage, seen, lock)
        with transaction(self.path) as db:
            append_exposure(db, {"checkpoints": ["sibling"], "prompt_groups": [], "receipt": "late receipt"})
        with self.assertRaisesRegex(LedgerError, "prior exposure"), transaction(self.path) as db:
            start(db, commitment, lineage, seen, lock)

    def test_late_exposure_invalidates_final_and_preserves_failure(self):
        lineage, seen, lock = self.prepare()
        with transaction(self.path) as db:
            commitment = reserve(db, lineage, seen, lock)
        with transaction(self.path) as db:
            run = start(db, commitment, lineage, seen, lock)
        with transaction(self.path) as db:
            append_exposure(db, {"checkpoints": [], "prompt_groups": ["2" * 64], "receipt": "late receipt"})
            recorded = finish(db, commitment, run["run"], lineage, seen, lock, "failed")
            self.assertEqual(recorded["status"], "failed")
            self.assertTrue(recorded["contaminated"])

    def test_retrospective_audit_marks_completed_final(self):
        lineage, seen, lock = self.prepare()
        with transaction(self.path) as db:
            commitment = reserve(db, lineage, seen, lock)
        with transaction(self.path) as db:
            run = start(db, commitment, lineage, seen, lock)
        with transaction(self.path) as db:
            self.assertFalse(finish(db, commitment, run["run"], lineage, seen, lock, "completed")["contaminated"])
        with transaction(self.path) as db:
            append_exposure(db, {"checkpoints": ["sibling"], "prompt_groups": [], "receipt": "recovered log"})
            self.assertTrue(audit(db, commitment, lineage, seen, lock))
            self.assertEqual(db.execute("SELECT status, contaminated FROM family_runs").fetchone(), ("completed", 1))


if __name__ == "__main__":
    unittest.main()
