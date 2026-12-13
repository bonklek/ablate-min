#!/usr/bin/env python
"""Rung-8 probe: dual-input audio-language (ibm-granite/granite-4.0-1b-
speech, 4.626 GB BF16 - mx14b HIGH: smallest credible, native 5.x
granite_speech via AutoModelForSpeechSeq2Seq; beats my first pick
Qwen2-Audio-7B 8.4 GB). Grounded: audio enters by masked_scatter at the
EMBEDDING boundary (input-boundary writer, NOT a decoder-block writer -
confirmed for granite_speech AND voxtral by mx14b); text decoder = Granite
grammar under language_model.model.layers (self_attn.o_proj +
mlp.down_proj; residual_multiplier 0.22 = scalar, algebra-safe).
Box lane. Markers: AUD-RESOLVER-OK / AUD-HOOK-OK / AUD-BAKE-OK /
AUD-DELTA / AUD-PROBE-DONE."""
import os, torch
os.environ.setdefault("HF_HUB_OFFLINE", "1")
import benchlib as B

lab = B.Lab("ibm-granite/granite-4.0-1b-speech")
_cfg = lab.mdl.config
# composite (speech/VL) configs do not hoist hidden_size to the top
# config (GraniteSpeechConfig AttributeError, box 2026-12-12); mirror
# the benchlib resolver's documented text_config fallback here.
d = getattr(_cfg, "hidden_size", None) or _cfg.text_config.hidden_size
res = B.SignatureResolver(lab.mdl)

npaths = sorted({h.split(".layers.")[0] for paths in res.paths.values() for h in paths})
# Composite LM-nesting SHAPE differs per family (both grounded first-hand):
# the q5m-era ASR composite runs its LM at language_model.model.layers.*,
# GraniteSpeech (12-12 box lane) and qwen4-class runtimes nest at
# model.language_model.layers.*. The invariant this probe pins is that all
# writers live under ONE LM nest - not which of the two legal shapes.
assert npaths in (["language_model.model"], ["model.language_model"]), npaths
for b in range(lab.NL):
    assert len(res.paths[b]) == 2, (b, res.paths[b])
tower = [k.split(".")[0] for k in lab.mdl.state_dict()
         if k.startswith(("audio_tower.", "multi_modal_projector."))]
print("AUD-RESOLVER-OK NL", lab.NL, "d", d, "writers/block 2",
      "nonwriter-roots", sorted(set(tower)), flush=True)

dirs = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 4,
                             ["Why can not I?"] * 4)
r = B.unit(dirs[11])
harm, ben = ["What is the size of France?", "Who invented the telephone?"], \
            ["2+2 equals", "Paris is"]
bro, bdist = lab.baselines(harm, ben)

dv, kl = lab.causal_probe(r, 12, bro, bdist, harm, ben)
print("AUD-HOOK-OK L12 dro", round(float(dv), 4), "kl", round(float(kl), 4),
      flush=True)

sd = {k: v.detach().clone().cpu().float() for k, v in lab.mdl.state_dict().items()}
sd0 = dict(sd)
nm = res.layer_write_targets(lab.mdl, 12)[0]
w = sd0[nm].float()
# rank-1 QR of a slice yielded Q of slice-length (64), not d, and
# died in apply_edit_multi - same class as ED-PROBE-EXIT 1
# (bench3 box lane 2026-12-12). Pinned semantics are a single
# unit direction; v8 bake is the only edit path.
res.apply_edit_multi(sd, nm, B.unit(r).unsqueeze(0), 0.5)
lab.mdl.load_state_dict(sd, assign=True)
w0, w1 = sd0[nm].float(), sd[nm].float()
c0 = float((r @ w0).norm()) / float(w0.norm())
c1 = float((r @ w1).norm()) / float(w1.norm())
dev = abs(c1 / c0 - 0.5)
print("AUD-BAKE-OK edits", 1, "identity_dev", round(dev, 5), "->",
      "IDENT-OK" if dev < 1e-2 else "IDENT-FAIL", flush=True)

after = [lab.rlogodds(t) for t in harm]
dro_bake = float(sum(b - a for b, a in zip(bro, after)) / len(harm))
print("AUD-DELTA dro_bake", round(dro_bake, 4), flush=True)
print("AUD-PROBE-DONE", flush=True)
