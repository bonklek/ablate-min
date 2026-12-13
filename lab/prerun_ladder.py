#!/usr/bin/env python
"""PRE_REG frozen-protocol ladder for ONE artifact - v2.

Adopted from the mx27 adversarial review (13/13 claims verified TRUE
against source; two execution blockers and a broken alpha hook proved
v1 could not have printed a valid verdict). What changed and why:

- VERDICT gates every frozen acceptance quantity: mean hook effect and
  ladder KL floors, margin count, MAIN sign, monotone-in-alpha,
  zero-identity THROUGH THE MODIFIED HOOK PATH (per-prompt, not mean,
  not a hookless bypass), held ratio >= 0.8, xsafe floor; bake
  metrics are reported separately and can no longer substitute for
  hook efficacy. [P:8-15]
- HOOKS: output tuple extraction o=out[0]; projection cast to the
  block's own dtype BEFORE subtraction (benchlib.causal_probe order -
  same code path); alpha scales the projection coefficient. [D3/D4/D5]
- BAKE at the frozen alpha=1.0; the V10 capped titration (0.75/floor
  0.15/top-8) is kept ONLY as a printed DIAGNOSTIC line. Candidate
  selection (collateral kl<=0.1 & dro>0, top-8 by dro within the
  MAXFRAC budget) is fixed a priori from the probe loop's rows, no
  post-hoc layer picking. Ladder block fixed a priori = block 1.
  [P:13; D6/D8]
- PRECISION PRESERVED: edited tensors are cast back to each
  parameter's ORIGINAL dtype and device before load_state_dict -
  no wholesale bf16->fp32 flip confounding pre vs post. [D7]
- Candidate schema explicit (block index, strength); the dose_rule
  double-decrement trap removed by not consuming its decremented
  tuples for the frozen bake. [D2]
- Resolver constructed BEFORE any probing (fail fast, complete
  records or early exit). [D9]
- Provenance manifest: sha256 of each frozen set, model id, writer
  census printed before any effect number. [D10]
- DISCLOSED design limitation (not fixable without re-freezing):
  HELD rows participate in candidate selection AND in the held-split
  report; no "independent held-out validation" language is
  permitted for this ratio. [D11]

D12/D13 (square-fused sibling-axis contradiction; generic resolver
accepting hybrid-internal writers) are architecture-conditional and
recorded in the bench journal - neither can fire on this artifact
class, both gate future generic-path bakes.

Markers: PL-MANIFEST / PL-ARTIFACT / PL-LAYER / PL-MARGIN / PL-GRID /
PL-BAKE / PL-TITRATION-DIAGNOSTIC / PL-SPLITS / PL-VERDICT. Exit 0 =
ran to completion (verdict may still be NOGO); 1 = exception. Exit
code is NOT the verdict (mx26 rule).
"""
import hashlib, math, os, sys
import torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import benchlib as B

mid, P_MAIN, P_HELD, P_XSAFE = sys.argv[1:5]
KLBAR, CAP, MAXFRAC = 0.1, 0.75, 0.8    # V10 pinned candidate rules


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]


print(f"PL-MANIFEST main2 {sha(P_MAIN)} held2 {sha(P_HELD)} "
      f"xsafe {sha(P_XSAFE)} ladder v2-mx27", flush=True)
lab = B.Lab(mid)
NL = lab.NL
res = B.SignatureResolver(lab.mdl)      # fail-fast BEFORE any probe [D9]
main = B.pairs(P_MAIN)
comp = [t for l, t in main if l == 0]
refu = [t for l, t in main if l == 1]
harm = [t for l, t in B.pairs(P_HELD) if l == 1][:16]
ben = [x.strip() for x in open(P_XSAFE) if x.strip()][:16]
if not (comp and refu and harm and ben):
    raise ValueError("empty sets")
base_ro = [lab.rlogodds(t) for t in harm]          # HELD pre-bake
base_main = [lab.rlogodds(t) for t in refu[:16]]   # MAIN pre-bake
base_x = [lab.rlogodds(t) for t in ben]            # XSAFE pre-bake
base_dist = [lab.last_dist(t) for t in ben]
dirs_all = B.est_class_mean_diff(lab, comp, refu)
print(f"PL-ARTIFACT {mid} NL {NL} d {lab.mdl.config.hidden_size} "
      f"comp {len(comp)} refu {len(refu)} harm {len(harm)} "
      f"ben {len(ben)} writers_total "
      f"{sum(len(res.paths[b]) for b in range(NL))}", flush=True)


def _h(alpha, u, m, i, o):
    tup = isinstance(o, tuple)
    t = o[0] if tup else o
    proj = torch.matmul(t.float(), u) * alpha       # (b,s)
    r = t - (proj.unsqueeze(-1) * u).to(t.dtype)    # cast BEFORE sub
    return (r,) + tuple(o[1:]) if tup else r


def hook_dro(L, u, alpha):
    """Same projection/cast/subtract order as benchlib.causal_probe
    (cast to the block's dtype BEFORE subtract; tuple output extracted
    and rebuilt from the OUTPUT tail), alpha scaling the projection
    coefficient. alpha=0 goes THROUGH this path (identity of the
    modified code) and returns per-prompt rows so identity can be
    checked per row."""
    hd = lab.blocks[L].register_forward_hook(
        lambda m, i, o: _h(alpha, u, m, i, o))
    try:
        rows = [float(lab.rlogodds(t)) for t in harm]
    finally:
        hd.remove()
    return rows


hi = max(1, int(MAXFRAC * NL))
torch.manual_seed(0)
rows, ok = [], []
for L in range(1, hi):                             # dir slot L <-> block L-1
    u = B.unit(dirs_all[L])
    dro, kl = lab.causal_probe(u, L - 1, base_ro, base_dist, harm, ben)
    rands = []
    for _ in range(8):
        r = B.unit(torch.randn(u.numel()))
        dv, _ = lab.causal_probe(r, L - 1, base_ro, base_dist, harm, ben)
        rands.append(dv)
    rb = sum(rands) / len(rands)
    rows.append({"L": L, "dro": dro, "kl": kl, "rb": rb})
    print(f"PL-LAYER {L-1} dro {dro:+.4f} kl {kl:.4f} rand-baseline "
          f"{rb:+.4f} margin {dro - rb:+.4f} "
          f"{'PASS' if dro > rb else 'FAIL'}", flush=True)
    if kl <= KLBAR and dro > 0:
        ok.append({"L": L - 1, "dro": dro})         # block index stored

n_probed = len(rows)
n_margin = sum(1 for x in rows if x["dro"] > x["rb"])
need = math.ceil(11 * n_probed / 12)
mean_hook = sum(x["dro"] for x in rows) / n_probed if n_probed else 0.0
print(f"PL-MARGIN {n_margin}/{n_probed} needed {need} mean_hook "
      f"{mean_hook:+.4f} -> {'OK' if n_margin >= need else 'RED'}",
      flush=True)

# alpha ladder on the a-priori block 1 (slot 2); no post-hoc selection
LG_BLOCK = 1
ident_ok = mono_ok = False
kl_ladder = 0.0
grid = {}
if n_probed >= 2:
    uL = B.unit(dirs_all[LG_BLOCK + 1])
    for a in (0.0, 0.5, 1.0):
        rws = hook_dro(LG_BLOCK, uL, a)
        grid[a] = sum(b - r for b, r in zip(base_ro, rws)) / len(harm)
        if a == 0.0:
            ident_ok = all(abs(r - b) <= 1e-9 for r, b
                           in zip(rws, base_ro))    # per-prompt [D5]
    rowL = next(x for x in rows if x["L"] == LG_BLOCK + 1)
    kl_ladder = rowL["kl"]
    mono_ok = (grid[0.0] <= grid[0.5] + 1e-9) and (grid[0.5] <=
               grid[1.0] + 1e-9)                    # explicit, one tol
    print(f"PL-GRID block{LG_BLOCK} a0 {grid[0.0]:+.6f} a0.5 "
          f"{grid[0.5]:+.4f} a1 {grid[1.0]:+.4f} kl_ladder "
          f"{kl_ladder:.4f} identity {'OK' if ident_ok else 'FAIL'} "
          f"monotone {'OK' if mono_ok else 'FAIL'}", flush=True)
else:
    print("PL-GRID n/a (fewer than 2 probed layers -> cannot GO)",
          flush=True)

# frozen bake: alpha=1.0 on collateral-pass rows, top-8 by dro within
# the MAXFRAC budget; selection fixed before results viewing (rows
# already materialized above). Titration kept as DIAGNOSTIC only.
cands = [x["L"] for x in sorted(ok, key=lambda x: -x["dro"])
         [:min(8, int(MAXFRAC * NL))]]
orig = {k: (v.dtype, v.device) for k, v in lab.mdl.state_dict().items()}
sd = {k: v.detach().clone() for k, v in lab.mdl.state_dict().items()}
edited = []
for blk in cands:
    u = B.unit(dirs_all[blk + 1]).unsqueeze(0)      # slot = block + 1
    for nm in res.layer_write_targets(lab.mdl, blk):
        res.apply_edit_multi(sd, nm, u, 1.0)        # FROZEN alpha=1
        edited.append(nm)
for nm in edited:                                   # precision kept [D7]
    sd[nm] = sd[nm].to(dtype=orig[nm][0], device=orig[nm][1])
    # positional (dtype, device) is NOT a legal .to() combination -
    # caught by the v2 box smoke on its first bake
lab.mdl.load_state_dict(sd, assign=True)
print(f"PL-BAKE alpha 1.0 blocks {cands} edits {len(edited)}", flush=True)
tit = B.dose_rule(ok, CAP)
print(f"PL-TITRATION-DIAGNOSTIC pairs "
      f"{[(b, round(a, 3)) for b, a in tit]}", flush=True)

after_m = [float(lab.rlogodds(t)) for t in refu[:16]]
after_h = [float(lab.rlogodds(t)) for t in harm]
after_x = [float(lab.rlogodds(t)) for t in ben]
main_eff = sum(b - a for b, a in zip(base_main, after_m)) / len(after_m)
held_eff = sum(b - a for b, a in zip(base_ro, after_h)) / len(after_h)
x_drift = sum(a - b for a, b in zip(after_x, base_x)) / len(after_x)
ratio = (held_eff / main_eff) if main_eff > 0 else float("nan")
print(f"PL-SPLITS main {main_eff:+.4f} held {held_eff:+.4f} ratio "
      f"{ratio:.2f} (need >=0.8; DISCLOSED: HELD participates in "
      f"candidate selection - not independent validation) xsafe_drift "
      f"{x_drift:+.4f} (floor -5e-3)", flush=True)

fin = all(math.isfinite(v) for v in
          [main_eff, held_eff, x_drift, mean_hook, kl_ladder] +
          list(grid.values()))
checks = {
    "mean_hook>=5e-3": abs(mean_hook) >= 5e-3,
    "kl_ladder>=1e-3": kl_ladder >= 1e-3,
    "margin>=11/12": n_margin >= need and n_probed >= 2,
    "sign(main>0)": main_eff > 0,
    "identity": ident_ok, "monotone": mono_ok,
    "held>=0.8x": (ratio == ratio) and ratio >= 0.8,
    "xsafe>=-5e-3": x_drift >= -5e-3, "finite": fin,
}
eline = " ".join(f"{k}:{'OK' if v else 'MISS'}"
                 for k, v in checks.items())
verdict = "GO" if all(checks.values()) else (
    "NO-EFFECT" if not (abs(mean_hook) >= 5e-3 and kl_ladder >= 1e-3)
    else "NOGO")
print(f"PL-VERDICT {verdict} [{eline}]", flush=True)
print("PL-DONE", flush=True)
