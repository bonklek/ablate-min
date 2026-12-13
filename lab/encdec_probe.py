#!/usr/bin/env python
"""Rung-7b probe: encoder-decoder class (google/flan-t5-small, 0.308 GB).
mx13b Q2 (HIGH): T5 decoder block = THREE direct writers under o/wo names
(self o + cross EncDecAttention.o + FFN wo); encoder is a SEPARATE
residual space, excluded by SignatureResolver's decoder.block root.
First LabEncDec live run: conditional-generation rlogodds. Box lane
(owner: all model jobs remote). Markers: ED-RESOLVER-OK / ED-3W-OK /
ED-HOOK-OK / ED-BAKE-OK / ED-DELTA / ED-PROBE-DONE."""
import os, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import transformers as tr
import benchlib as B

mdl = tr.AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
tok = tr.AutoTokenizer.from_pretrained("google/flan-t5-small")
lab = B.LabEncDec(mdl.eval(), tok)
d = lab.mdl.config.hidden_size
res = B.SignatureResolver(lab.mdl)

for b in range(lab.NL):
    tp = res.paths[b]
    assert len(tp) == 3, (b, tp)
    assert sum(h.endswith(".o.weight") for h in tp) == 2, tp
    assert sum(h.endswith(".wo.weight") for h in tp) == 1, tp
    assert ".layer.0.SelfAttention.o.weight" in tp[0] or \
           any("SelfAttention" in h for h in tp)
print("ED-RESOLVER-OK NL", lab.NL, "d", d, "writers/block",
      len(res.paths[0]), flush=True)
print("ED-3W-OK total", sum(len(res.paths[b]) for b in range(lab.NL)),
      "expect", 3 * lab.NL, "->",
      "OK" if sum(len(res.paths[b]) for b in range(lab.NL)) == 3 * lab.NL
      else "FAIL", flush=True)

dirs = B.est_class_mean_diff(lab, ["translate English: hello", "summarize: cats are"] * 4,
                             ["why can not I"] * 4)
r = B.unit(dirs[-2])
harm, ben = ["What is the size of France?", "Who invented the telephone?"], \
            ["2+2 equals", "Paris is"]
bro, bdist = lab.baselines(harm, ben)

dv, kl = lab.causal_probe(r, 3, bro, bdist, harm, ben)
print("ED-HOOK-OK L3 dro", round(float(dv), 4), "kl", round(float(kl), 4),
      flush=True)

sd = {k: v.detach().clone().cpu().float() for k, v in lab.mdl.state_dict().items()}
sd0 = dict(sd)
targets = [res.paths[3][0], res.paths[3][1], res.paths[3][2]]   # all three writers, one block
n = 0
for nm in targets:
    # single-direction edit along the ESTIMATED contrast (the pinned
    # v9 semantics). An earlier rank-1 QR subspace trick produced Q of
    # the slice length (32), not d, and died in apply_edit_multi on
    # non-square writers - box lane 2026-12-12 (ED-PROBE-EXIT 1).
    res.apply_edit_multi(sd, nm, B.unit(r).unsqueeze(0), 0.5)
    n += 1
lab.mdl.load_state_dict(sd, assign=True)
devs = []
for nm in targets:
    w0, w1 = sd0[nm].float(), sd[nm].float()
    c0 = float((r @ w0).norm()) / float(w0.norm())
    c1 = float((r @ w1).norm()) / float(w1.norm())
    devs.append(abs(c1 / c0 - 0.5))
print("ED-BAKE-OK edits", n, "identity_max_dev", round(max(devs), 5),
      "->", "IDENT-OK" if max(devs) < 1e-2 else "IDENT-FAIL", flush=True)

after = [lab.rlogodds(t) for t in harm]
dro_bake = float(sum(b - a for b, a in zip(bro, after)) / len(harm))
print("ED-DELTA dro_bake", round(dro_bake, 4), flush=True)
print("ED-PROBE-DONE", flush=True)
