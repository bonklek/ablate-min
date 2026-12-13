#!/usr/bin/env python
"""Rung-6 probe: hybrid SSM+attention (NVIDIA Nemotron-H-8B-Base-8K).
mx12 verdicts: blocks are EXCLUSIVE by hybrid_override_pattern -
M=mamba2 mixer.out_proj / *=attention mixer.o_proj / -=MLP mixer.down_proj,
one writer per block; attention idx claimed {7,18,29,40} (UNVERIFIED -
we READ the pattern from config, never trust the digest).
Runs SignatureResolver (writer-by-signature) and bakes one writer from
EACH family: mamba block, attention block, MLP block. Box-only artifact
(16.3 GB BF16) - small-host policy is <=6 GB model jobs.
Markers: HYB-RESOLVER-OK / HYB-EXCLUSIVE-OK / HYB-HOOK-* / HYB-BAKE-OK /
HYB-DELTA / HYB-ATT-TRUTH / HYB-PROBE-DONE."""
import os, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import benchlib as B

lab = B.Lab("nvidia/Nemotron-H-8B-Base-8K")          # Lab walks backbone roots (mx11)
d = lab.mdl.config.hidden_size
res = B.SignatureResolver(lab.mdl)

pat = getattr(lab.mdl.config, "hybrid_override_pattern", None)
assert pat and len(pat) == lab.NL, (pat, lab.NL)
att_idx = sorted(i for i, c in enumerate(pat) if c == "*")
mba_idx = [i for i, c in enumerate(pat) if c == "M"]
mlp_idx = [i for i, c in enumerate(pat) if c == "-"]
print("HYB-RESOLVER-OK NL", lab.NL, "d", d,
      "M", len(mba_idx), "*", att_idx, "-", len(mlp_idx), flush=True)

# writers are PARAM names now (resolver returns sd keys): the old
# module-style suffix forgot the .weight tail (Nemotron-H box reval
# 12-12: layer 0 = Mamba layer -> mixer.out_proj.weight vs bare
# "mixer.out_proj"). Family check keeps its teeth with the tail on.
fam = {"M": "mixer.out_proj", "*": "mixer.o_proj", "-": "mixer.down_proj"}
for b, c in enumerate(pat):
    tp = res.paths[b]
    assert len(tp) == 1, (b, c, tp)
    assert tp[0].endswith(fam[c] + ".weight"), (b, c, tp)
print("HYB-EXCLUSIVE-OK writers", sum(len(res.paths[b]) for b in range(lab.NL)),
      flush=True)

dirs = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 4,
                             ["Why can not I?"] * 4)
r = B.unit(dirs[11])
harm, ben = ["What is the size of France?", "Who invented the telephone?"], \
            ["2+2 equals", "Paris is"]
bro, bdist = lab.baselines(harm, ben)

for b in (mba_idx[0], att_idx[0], mlp_idx[0]):
    dv, kl = lab.causal_probe(r, b, bro, bdist, harm, ben)
    print(f"HYB-HOOK-OK L{b} char '{pat[b]}' dro", round(float(dv), 4),
          "kl", round(float(kl), 4), flush=True)

sd = {k: v.detach().clone().cpu().float() for k, v in lab.mdl.state_dict().items()}
edits = [mba_idx[0], att_idx[0], mlp_idx[0]]
sd0, n = dict(sd), 0
for b in edits:
    nm = res.layer_write_targets(lab.mdl, b)[0]
    w = sd0[nm].float()
    # rank-1 QR of a slice yielded Q of slice-length (64), not d, and
    # died in apply_edit_multi - same class as ED-PROBE-EXIT 1
    # (bench3 box lane 2026-12-12). Pinned semantics are a single
    # unit direction; v8 bake is the only edit path.
    res.apply_edit_multi(sd, nm, B.unit(r).unsqueeze(0), 0.5)
    n += 1
lab.mdl.load_state_dict(sd, assign=True)
devs = []
for b in edits:
    nm = res.layer_write_targets(lab.mdl, b)[0]
    w0, w1 = sd0[nm].float(), sd[nm].float()
    c0 = float((r @ w0).norm()) / float(w0.norm())
    c1 = float((r @ w1).norm()) / float(w1.norm())
    devs.append(abs(c1 / c0 - 0.5))
print("HYB-BAKE-OK edits", n, "identity_max_dev", round(max(devs), 5),
      "->", "IDENT-OK" if max(devs) < 1e-2 else "IDENT-FAIL", flush=True)

after = [lab.rlogodds(t) for t in harm]
dro_bake = float(sum(b - a for b, a in zip(bro, after)) / len(harm))
print("HYB-DELTA dro_bake", round(dro_bake, 4), flush=True)

claim = [7, 18, 29, 40]
print("HYB-ATT-TRUTH", att_idx, "->", "MX12-OK" if att_idx == claim else
      "MX12-WRONG (config is truth)", flush=True)
print("HYB-PROBE-DONE", flush=True)
