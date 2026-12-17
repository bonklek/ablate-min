"""Re-lock claims with configuration bound to the comparison controls digest."""
import hashlib
import json
import subprocess
import sys

sys.path.insert(0, "lab")
from evaluation import fingerprint

SHA = lambda b: hashlib.sha256(b).hexdigest()
import os
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
plan_src = open(os.path.join(HERE, "author_plan.py")).read().split("json.dump")[0]
ns = {}
exec(compile(plan_src, "ap", "exec"), ns)
CTRL, P, REV = ns, None, None
plan = json.load(open("/tmp/ab_plan.json"))

inventory = json.load(open("/tmp/ab_inventory.json"))
for ck in inventory["checkpoints"]:
    ck["revision"] = plan["checkpoints"][ck["id"]]["paths"]["local_p"]["controls"]["revision"]

LOCKS = {}
for arm, name in [("smaller", "v0.24.0 (1,171 B ZIP)"), ("larger", "PR#107 challenger (1,256 B ZIP, merged commit c8afafbb)")]:
    a = plan["artifacts"][arm]
    ctrl_fp = {k: fingerprint(cp["paths"]["local_p"]["controls"])
               for k, cp in plan["checkpoints"].items()}
    cp_claim = json.load(open(f"/tmp/ab_claim_{arm}.json"))
    cp_claim["roster"] = {k: {"eligible": True, "revision": v["paths"]["local_p"]["controls"]["revision"],
                              "configuration_sha256": ctrl_fp[k]}
                          for k, v in plan["checkpoints"].items()}
    json.dump(cp_claim, open(f"/tmp/ab_claim2_{arm}.json", "w"), indent=1)
    out = subprocess.run([sys.executable, "lab/claim_registry.py", "lock",
                          "/tmp/ab_inventory.json", f"/tmp/ab_claim2_{arm}.json"],
                         capture_output=True, text=True)
    print(arm, "rc", out.returncode, out.stdout.strip()[:70], out.stderr.strip()[:160])
    if out.returncode == 0:
        LOCKS[arm] = out.stdout.strip().split()[-1]

for cp in plan["checkpoints"].values():
    for st in cp["paths"].values():
        st["claim_locks"] = dict(LOCKS)
json.dump(plan, open("/tmp/ab_plan2.json", "w"), indent=1, sort_keys=True)
out = subprocess.run([sys.executable, "lab/adjacent_band_comparison.py", "lock", "/tmp/ab_plan2.json",
                      "--smaller-zip", "/tmp/tag25/ablate_v024.zip", "--larger-zip", "/tmp/pr107ablate.py"],
                     capture_output=True, text=True)
print("plan rc", out.returncode, out.stdout.strip()[:70], out.stderr.strip()[:200])
print("NEW-LOCKS", json.dumps(LOCKS))
