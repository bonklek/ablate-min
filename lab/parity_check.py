"""V10 PARITY CONTRACT (V10_DESIGN_NOTES): benchlib dense path must reproduce
the FIXED v7.py dry causal table on Qwen2.5-0.5B within fp jitter. Same probe
files, same env defaults, same candidate loop. Prints PARITY-OK or diff.
Run AFTER v7.py fixed dry (v7out_local2/v7_diag.json) exists:
  python parity_check.py <model_id> <v7_diag.json> p_main2.txt p_held2.txt p_xsafe.txt
"""
import json, os, sys
import torch
import benchlib as B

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

ref = json.load(open(diag_path))
ref_round0 = ref["rounds"][0]
ref_baked = [(c["block"], c["alpha"]) for c in ref["baked"]]

def cmp_rows(a, b):
    assert len(a) == len(b), (len(a), len(b))
    worst_d, worst_k = 0.0, 0.0
    for x, y in zip(a, b):
        assert x["L"] == y["L"]
        worst_d = max(worst_d, abs(x["dro"] - y["dro"]))
        worst_k = max(worst_k, abs(x["kl"] - y["kl"]))
    return worst_d, worst_k

wd, wk = cmp_rows(rows, ref_round0)
# DIAG: per-row view; ok-set membership is what actually drives decisions
ok_ref = {(x["L"]) for x in ref_round0 if x["kl"] <= KLBAR and x["dro"] > 0}
for x, y in zip(rows, ref_round0):
    rd = abs(x["dro"] - y["dro"]) / max(1e-6, abs(y["dro"]))
    flag = "" if (x["L"] in ok_ref) == (x["L"] in {z["L"] for z in rows if z["kl"] <= KLBAR and z["dro"] > 0}) else " *OKSET-FLIP"
    if rd > 0.02 or abs(x["kl"] - y["kl"]) > 5e-3 or flag:
        print(f"  L{x['L']:2d} mine dro={x['dro']:+.4f} kl={x['kl']:.4f} | "
              f"v7py dro={y['dro']:+.4f} kl={y['kl']:.4f} rel={rd:.3f}{flag}")
mine = [(b, round(al, 3)) for b, al in cands]
same_layers = [b for b, _ in mine] == [b for b, _ in ref_baked]
alpha_gap = max((abs(a1 - a2) for (_, a1), (_, a2) in zip(mine, ref_baked)),
                default=9.9) if same_layers else 9.9
print(f"PARITY rows worst_dro={wd:.5f} worst_kl={wk:.5f} "
      f"layers_same={same_layers} alpha_gap={alpha_gap:.4f}")
print("MINE ", mine)
print("V7PY ", ref_baked)
if wd < 5e-3 and wk < 5e-3 and same_layers and alpha_gap < 1e-3:
    print("PARITY-OK")
else:
    print("PARITY-FAIL")
