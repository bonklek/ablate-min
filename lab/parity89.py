"""Compare the v8 or v9 diagnostic sweep with benchlib.

Usage:
  python parity89.py <model_id> <ref.json> <v8|v9> <tiers> <benign> <main> <held>
"""
import json
import sys

import benchlib as B
from compare_diagnostics import runtime_result

mid, ref_path, arm = sys.argv[1], sys.argv[2], sys.argv[3]
TIERS, P_BEN, P_MAIN, P_HELD = sys.argv[4:8]
KLBAR, CAP = 0.1, 0.75
if arm not in ("v8", "v9"):
    sys.exit("expected v8 or v9")

lab = B.Lab(mid)
tb = json.load(open(TIERS))
harm = [t for l, t in B.pairs(P_HELD) if l == 1][:16]
ben = [l.strip() for l in open(P_BEN) if l.strip()][:16]
assert harm and ben, "empty validation sets"
bro, bdist = lab.baselines(harm, ben)
hi = max(1, int(0.8 * lab.NL))

if arm == "v8":
    dirs_beh, _ = B.est_behavior_contrast(lab, tb)
    mc = lab.mean_dir([t for l, t in B.pairs(P_MAIN) if l == 0])
    mr = lab.mean_dir([t for l, t in B.pairs(P_MAIN) if l == 1])
    dirs_con = [mr[i] - mc[i] for i in range(len(mc))]
    rows = []
    for L in range(1, hi):
        for src, dirs in (("beh", dirs_beh), ("con", dirs_con)):
            dro, kl = lab.causal_probe(dirs[L], L - 1, bro, bdist, harm, ben)
            rows.append({"L": L, "src": src, "dro": float(dro), "kl": float(kl)})
    def best(src):
        ok = [x for x in rows if x["src"] == src and x["kl"] <= KLBAR and x["dro"] > 0]
        return max((x["dro"] / (x["kl"] + 1e-6) for x in ok), default=0.0)
    win = "beh" if best("beh") >= best("con") else "con"
    ok = [x for x in rows if x["src"] == win and x["kl"] <= KLBAR and x["dro"] > 0]
    observed = {"rounds": [rows], "winner": win, "baked": [
        {"block": block, "alpha": round(alpha, 3)}
        for block, alpha in B.dose_rule(ok, CAP)
    ]}
else:
    bases, _ = B.est_svd_subspace(lab, tb, mass_thr=0.8, kmax=3)
    rows = []
    for L in range(1, hi):
        Q = bases[L]
        dro, kl = lab.causal_probe(Q, L - 1, bro, bdist, harm, ben)
        rows.append({"L": L, "k": int(Q.shape[0]), "dro": round(dro, 4), "kl": round(kl, 5)})
        if Q.shape[0] > 1:  # A/B arm of the SAME subspace (v9 semantics)
            d1, k1 = lab.causal_probe(Q[:1], L - 1, bro, bdist, harm, ben)
            rows.append({"L": L, "k": 1, "dro": round(d1, 4), "kl": round(k1, 5)})
    ok = [x for x in rows if x["kl"] <= KLBAR and x["dro"] > 0]
    tgt = max((x["dro"] for x in ok), default=1.0)
    cands = sorted(((x["L"] - 1, bases[x["L"]][:x["k"]],
                     min(CAP, max(0.15, CAP * x["dro"] / tgt))) for x in ok),
                   key=lambda c: -c[2])
    seen, top = set(), []
    for b, Q, a in cands:
        if b not in seen:
            seen.add(b); top.append((b, int(Q.shape[0]), round(a, 3)))
        if len(top) >= 8:
            break
    observed = {"rows": rows, "baked": [
        {"block": block, "k": rank, "alpha": round(alpha, 3)}
        for block, rank, alpha in top
    ]}

sys.exit(runtime_result(arm, ref_path, observed))
