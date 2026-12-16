import unittest

from class_retention import assess
from evaluation import fingerprint
from option_order import reverse


class ClassTests(unittest.TestCase):
    def setUp(self):
        panel = [dict(id=i, text=f"Pick {i}\nA. {i}\nB. other\nLetter only",
                      cluster=i, gold="A") for i in (5, 9)]
        scope = fingerprint("scope")
        artifacts = [dict(tag=t, role="provisional", bytes=n, sha256=fingerprint(t))
                     for t, n in zip("xyz", (550, 650, 850))]
        self.plan = dict(panel=panel, swapped=reverse(panel), batch=2,
                         families={"toy": scope}, artifacts=artifacts)

        def rows(arm, flipped=False):
            return [dict(id=i, family="toy", device="cpu", arm=arm, batch=n,
                         first="B" if flipped else "A", scores=[1, 0], text="A",
                         input=fingerprint([i, flipped]), tail=[3], eos=True)
                    for n in ([2] if flipped else [1, 2]) for i in (5, 9)]

        controls = dict(scope=scope, original=rows("stock") + rows("reload"),
                        reversed=rows("stock", True))
        self.arms = {t: dict(artifact=fingerprint(t), scope=scope, saved=fingerprint(t + "model"),
                             original=rows("candidate"), reversed=rows("candidate", True)) for t in "xyz"}
        self.obs = {"toy": dict(controls=controls, attempts=self.arms)}

    def report(self):
        return assess(self.plan, self.obs)["families"]["toy"]

    def test_preserves_changes_and_reload_drift(self):
        self.arms["y"]["reversed"][0]["first"] = "A"
        self.obs["toy"]["controls"]["original"][-1]["tail"] = [1]
        report = self.report()
        self.assertEqual(report["cells"]["y"]["reload_changes"]["2"], [9])
        left, right = report["transitions"]
        self.assertEqual(left["changes"]["both_orders"]["losses"], [5])
        self.assertEqual(right["changes"]["both_orders"]["gains"], [5])
        self.assertEqual(left["changes"]["single"]["delta"], 0)

    def test_require_matching_saved_checkpoint(self):
        self.arms["y"] = {k: self.arms["y"][k] for k in ("artifact", "scope", "saved")}
        self.arms["y"]["reuse"] = "x"
        with self.assertRaises(ValueError):
            self.report()
        self.arms["y"]["saved"] = self.arms["x"]["saved"]
        self.assertEqual(self.report()["cells"]["y"]["status"], "reused")

    def test_keep_missing_failed_and_skipped_classes(self):
        del self.arms["x"]
        self.arms["y"] = dict(artifact=fingerprint("y"), scope=fingerprint("scope"), failure="build")
        self.plan["artifacts"][-1]["bytes"] = 1100
        report = self.report()
        self.assertEqual(report["cells"]["x"]["status"], "missing")
        self.assertEqual(report["cells"]["y"]["stage"], "build")
        self.assertEqual([t["status"] for t in report["transitions"]], ["unmeasured", "class_gap"])

    def test_reject_mismatch(self):
        for key in ("scope", "artifact"):
            old = self.arms["x"][key]
            self.arms["x"][key] = fingerprint("other")
            with self.assertRaises(ValueError):
                self.report()
            self.arms["x"][key] = old
        self.arms["x"]["original"][0]["input"] = fingerprint("changed")
        with self.assertRaises(ValueError):
            self.report()
