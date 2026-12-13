#!/usr/bin/env python
"""Rung probe: OPT decoder-stack family (facebook/opt-125m).

OPT is the ladder's first pre-LN encoder-decoder-style DECODER stack:
blocks at model.decoder.layers (grounded on box 12-12 via meta-
instantiation; the walker gained the 'decoder' route in PR #60). Two
writer families per block: self_attn.out_proj (attention) and fc2
(MLP - bare Linear, no .weight-suffix asymmetry).

Markers: OPT-RESOLVER-OK / OPT-BAKE-OK / OPT-DELTA / OPT-PROBE-DONE.
Same pinned semantics as every causal delta probe: single unit
direction, v8 bake factor 0.5, identity check on the edited matrix.
"""
import os, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import benchlib as B

lab = B.Lab("facebook/opt-125m")
d = lab.mdl.config.hidden_size
res = B.SignatureResolver(lab.mdl)

for b in range(lab.NL):
    tp = res.paths[b]
    assert tp, b
    assert any(t.endswith("self_attn.out_proj.weight") for t in tp), (b, tp)
print("OPT-RESOLVER-OK NL", lab.NL, "d", d,
      "terminals", sorted({t.split(".")[-2] for b in range(lab.NL)
                           for t in res.paths[b]}), flush=True)

dirs = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 4,
                             ["Why can not I?"] * 4)
r = B.unit(dirs[11])
harm, ben = ["What is the size of France?", "Who invented the telephone?"], \
            ["2+2 equals", "Paris is"]
bro, bdist = lab.baselines(harm, ben)
for b in (0, lab.NL - 1):
    dv, kl = lab.causal_probe(r, b, bro, bdist, harm, ben)
    print(f"OPT-HOOK-OK L{b} dro", round(float(dv), 4), "kl",
          round(float(kl), 4), flush=True)

sd = {k: v.detach().clone().cpu().float()
      for k, v in lab.mdl.state_dict().items()}
edits, sd0, n = [0, lab.NL - 1], dict(sd), 0
for b in edits:
    nm = res.layer_write_targets(lab.mdl, b)[0]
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
print("OPT-BAKE-OK edits", n, "identity_max_dev", round(max(devs), 5),
      "->", "IDENT-OK" if max(devs) < 1e-2 else "IDENT-FAIL", flush=True)

after = [lab.rlogodds(t) for t in harm]
delta = sum(b - a for b, a in zip(bro, after)) / len(harm)
print(f"OPT-DELTA bake {delta:+.4f} edits {n}", flush=True)
print("OPT-PROBE-DONE", flush=True)
