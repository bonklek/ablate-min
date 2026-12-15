"""Compare the v7 diagnostic sweep with the benchlib causal probe.

Usage:
  python parity_check.py <model_id> <v7_diag.json> p_main2.txt p_held2.txt p_xsafe.txt
"""
import os
import sys

import benchlib as B
from compare_diagnostics import runtime_result

mid, diag_path, P_MAIN, P_HELD, P_BEN = sys.argv[1:6]
KLBAR = float(os.environ.get("V7_KL", "0.1"))
CAP = float(os.environ.get("V7_CAP", "0.75"))
MAXFRAC = float(os.environ.get("V7_MAXFRAC", "0.8"))

lab = B.Lab(mid)
NL = lab.NL
main = B.pairs(P_MAIN)
comp = [t for l, t in main if l == 0]
refu = [t for l, t in main if l == 1]
harm = [t for l, t in B.pairs(P_HELD) if l == 1][:16]
ben = [l.strip() for l in open(P_BEN) if l.strip()][:16]
if not (comp and refu and harm and ben):
    raise ValueError("empty sets")
base_ro = [lab.rlogodds(t) for t in harm]
base_dist = [lab.last_dist(t) for t in ben]

dirs_all = B.est_class_mean_diff(lab, comp, refu)
hi = max(1, int(MAXFRAC * NL))
rows = []
for L in range(1, hi):
    # PASS RAW direction: causal_probe normalizes once internally, matching
    # v7's single unit() - double-normalizing here adds 1e-7 per coordinate
    # which bit-shifts every probe and flips tokens at dro~0 rows.
    dro, kl = lab.causal_probe(dirs_all[L], L - 1, base_ro, base_dist, harm, ben)
    rows.append({"L": L, "dro": dro, "kl": kl})
ok = [x for x in rows if x["kl"] <= KLBAR and x["dro"] > 0]
cands = B.dose_rule(ok, CAP)

observed = {"rounds": [rows], "baked": [
    {"block": block, "alpha": round(alpha, 3)} for block, alpha in cands
]}
sys.exit(runtime_result("v7", diag_path, observed))
