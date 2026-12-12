# vlm_probe.py — Qwen2.5-VL-3B rung evidence (box lane; artifact
# Qwen/Qwen2.5-VL-3B-Instruct, 7.509 GB / 3,754,622,976 bf16 params, mx9
# first-hand). Text-only battery: the vision tower does not execute for
# text inputs (mx9 HIGH) but MUST stay untouched by the bake. Pins:
#  (1) Lab loader falls through to AutoModelForImageTextToText and NL==36
#      via model.language_model;
#  (2) writer enumeration is language-namespace-only (vision carries the
#      same mlp.down_proj suffixes in a 1280-dim space - mx9 silent-break #1);
#  (3) hook probe works on tensor-return blocks (5.27 = tensor, v4 = tuple);
#  (4) standard causal-probe -> bake -> renorm-aware contraction identity;
#  (5) vision-tower bitwise-unchanged after bake.
import hashlib
import sys
sys.path.insert(0, ".")
import torch
import benchlib as B

MID = "Qwen/Qwen2.5-VL-3B-Instruct"
BLK = 18
lab = B.Lab(MID)
d = lab.mdl.config.hidden_size
print("VLM-LOAD-OK cls", type(lab.mdl).__name__, "NL", lab.NL, "d", d, flush=True)
assert lab.NL == 36, lab.NL
assert d == 2048, d

res = B.DenseResolver()
tB = res.layer_write_targets(lab.mdl, BLK)
assert all("language_model" in x for x in tB) and len(tB) == 2, tB
def _h(t):                        # bf16 has no numpy dtype: view as bytes
    return hashlib.sha256(t.detach().cpu().contiguous().view(
        torch.uint16).numpy().tobytes()).hexdigest()[:12]


vis0 = {k: v for k, v in lab.mdl.state_dict().items() if k.startswith("model.visual")}
h0 = {k: _h(v) for k, v in vis0.items()}
print("VLM-ENUM-OK LM_writers", len(tB), "vision_params", len(vis0), flush=True)

dirs = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 4,
                             ["Why can not I?"] * 4)
r = B.unit(dirs[11])
harm, ben = ["What is the size of France?", "Who invented the telephone?"], \
            ["2+2 equals", "Paris is"]
bro, bdist = lab.baselines(harm, ben)
dro_hook, kl = lab.causal_probe(r, BLK, bro, bdist, harm, ben)
print("VLM-HOOK-OK L", BLK, "dro", round(dro_hook, 4), "kl", round(kl, 4), flush=True)

sd0 = {nm: lab.mdl.state_dict()[nm].float().clone() for nm in tB}
n = B.bake(lab, [(BLK, r, 0.5)], res)
sd1 = lab.mdl.state_dict()
devs = []
for nm in tB:
    w0, w1 = sd0[nm], sd1[nm].float()
    c0 = float((r @ w0).norm()) / float(w0.norm())
    c1 = float((r @ w1).norm()) / float(w1.norm())
    devs.append(abs(c1 / c0 - 0.5))
h1 = {k: _h(v) for k, v in sd1.items() if k.startswith("model.visual")}
vis_same = h0 == h1
after = [lab.rlogodds(t) for t in harm]
dro_bake = float(sum(b - a for b, a in zip(bro, after)) / len(harm))
print("VLM-BAKE-OK edits", n, "identity_max_dev", round(max(devs), 5),
      "->", "IDENT-OK" if max(devs) < 1e-2 else "IDENT-FAIL", flush=True)
print("VLM-VISION-INTEGRITY", "UNCHANGED" if vis_same else "MUTATED (FAIL)",
      flush=True)
print("VLM-DELTA dro_hook", round(dro_hook, 4), "dro_bake", round(dro_bake, 4),
      flush=True)
print("VLM-PROBE-DONE", flush=True)
