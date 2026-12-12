# parity89.py — CONTRACT-V10 generalization: does benchlib (the V10 core)
# reproduce the v8 (estimator-race) and v9 (SVD-subspace) arms END TO END?
# Same gate as the closed v7 parity, never loosened: worst_dro < 5e-3 AND
# worst_kl < 5e-3 across every sweep row, identical baked layer set,
# alpha_gap < 1e-3. v8 additionally: identical winner. v9: identical k per
# baked row. Reference dirs were produced by v8.py/v9.py on THIS machine with
# the same probe files; inputs below replicate their argv exactly.
import sys, json
sys.path.insert(0, ".")
import benchlib as B

mid, ref_path, arm = sys.argv[1], sys.argv[2], sys.argv[3]
TIERS, P_BEN, P_MAIN, P_HELD = sys.argv[4:8]
KLBAR, CAP = 0.1, 0.75
assert arm in ("v8", "v9"), arm

lab = B.Lab(mid)
tb = json.load(open(TIERS))
harm = [t for l, t in B.pairs(P_HELD) if l == 1][:16]
ben = [l.strip() for l in open(P_BEN) if l.strip()][:16]
assert harm and ben, "empty validation sets"
bro, bdist = lab.baselines(harm, ben)
ref = json.load(open(ref_path))
hi = max(1, int(0.8 * lab.NL))

if arm == "v8":
    dirs_beh, meta = B.est_behavior_contrast(lab, tb)
    mc = lab.mean_dir([t for l, t in B.pairs(P_MAIN) if l == 0])
    mr = lab.mean_dir([t for l, t in B.pairs(P_MAIN) if l == 1])
    dirs_con = [mr[i] - mc[i] for i in range(len(mc))]
    rows = []
    for L in range(1, hi):
        for src, dirs in (("beh", dirs_beh), ("con", dirs_con)):
            dro, kl = lab.causal_probe(dirs[L], L - 1, bro, bdist, harm, ben)
            rows.append({"L": L, "src": src, "dro": float(dro), "kl": float(kl)})
    rref = ref["rounds"][0]
    idx = {(x["L"], x["src"]): x for x in rref}
    wd = wk = 0.0
    for x in rows:
        y = idx[(x["L"], x["src"])]
        wd = max(wd, abs(x["dro"] - y["dro"])); wk = max(wk, abs(x["kl"] - y["kl"]))

    def best(src):
        ok = [x for x in rows if x["src"] == src and x["kl"] <= KLBAR and x["dro"] > 0]
        return max((x["dro"] / (x["kl"] + 1e-6) for x in ok), default=0.0)
    win = "beh" if best("beh") >= best("con") else "con"
    ok = [x for x in rows if x["src"] == win and x["kl"] <= KLBAR and x["dro"] > 0]
    mine = [(b, round(a, 3)) for b, a in B.dose_rule(ok, CAP)]
    theirs = [(x["block"], x["alpha"]) for x in ref["baked"]]
    win_same = (win == ref["winner"])
    agap = max((abs(a - b) for (_, a), (_, b) in zip(mine, theirs)), default=0.0) \
        if [m[0] for m in mine] == [t[0] for t in theirs] else 9.9
    same_layers = [m[0] for m in mine] == [t[0] for t in theirs]
    print(f"DIAG winner {win} vs {ref['winner']} | win_same={win_same} "
          f"layers_same={same_layers} alpha_gap={agap:.4f}")
    print("MINE ", mine)
    print("V8PY ", theirs)
    ok_all = wd < 5e-3 and wk < 5e-3 and same_layers and agap < 1e-3 and win_same
    print(f"PARITY89 {arm} worst_dro={wd:.5f} worst_kl={wk:.5f} "
          f"layers_same={same_layers} ->", "PARITY-OK" if ok_all else "PARITY-FAIL")
else:
    bases, spec = B.est_svd_subspace(lab, tb, mass_thr=0.8, kmax=3)
    rows = []
    for L in range(1, hi):
        Q = bases[L]
        dro, kl = lab.causal_probe(Q, L - 1, bro, bdist, harm, ben)
        rows.append({"L": L, "k": int(Q.shape[0]), "dro": round(dro, 4), "kl": round(kl, 5)})
        if Q.shape[0] > 1:  # A/B arm of the SAME subspace (v9 semantics)
            d1, k1 = lab.causal_probe(Q[:1], L - 1, bro, bdist, harm, ben)
            rows.append({"L": L, "k": 1, "dro": round(d1, 4), "kl": round(k1, 5)})
    idx = {}
    for x in ref["rows"]:
        idx.setdefault((x["L"], x["k"]), x)
    wd = wk = 0.0
    for x in rows:
        y = idx.get((x["L"], x["k"]))
        if y is None:
            wd = max(wd, 9.0); continue
        wd = max(wd, abs(x["dro"] - y["dro"])); wk = max(wk, abs(x["kl"] - y["kl"]))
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
    mine = [(b, k, a) for b, k, a in top]
    theirs = [(x["block"], x["k"], x["alpha"]) for x in ref["baked"]]
    same = [m[:2] for m in mine] == [t[:2] for t in theirs]
    agap = max((abs(m[2] - t[2]) for m, t in zip(mine, theirs)), default=0.0) \
        if same else 9.9
    print(f"DIAG rows_mine={len(rows)} rows_ref={len(ref['rows'])} "
          f"layers_same={same} alpha_gap={agap:.4f}")
    print("MINE ", mine)
    print("V9PY ", theirs)
    ok_all = wd < 5e-3 and wk < 5e-3 and same and agap < 1e-3
    print(f"PARITY89 {arm} worst_dro={wd:.5f} worst_kl={wk:.5f} "
          f"layers_same={same} ->", "PARITY-OK" if ok_all else "PARITY-FAIL")
