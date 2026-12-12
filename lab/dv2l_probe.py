# dv2l_probe.py — DeepSeek-V2-Lite rung evidence (box lane; artifact
# deepseek-ai/DeepSeek-V2-Lite-Chat, 29.26 GiB bf16, mx8-verified naming).
# Pins: (1) resolver absorbs the mixed kit - L0 DENSE MLP target + 2D-or-3D
# expert down_proj + shared_experts + o_proj everywhere; (2) hook dro at a
# MoE layer on real weights; (3) THE mx8 CLAIM, first measurement: baking
# ONLY o_proj (left-projection at the final write, nothing inside the MLA
# bottleneck) vs hook-removal at the same block - the two differ by the
# (I-P)x accumulated-stream term; we QUANTIFY that gap instead of assuming
# they are interchangeable. Contraction identity checked renorm-aware
# (r_dir/r_perp == 1-alpha).
import sys
sys.path.insert(0, ".")
import torch
import benchlib as B

MID = "deepseek-ai/DeepSeek-V2-Lite-Chat"
lab = B.Lab(MID)
d = lab.mdl.config.hidden_size
res = B.MoEResolver(lab.mdl)
t0 = res.layer_write_targets(lab.mdl, 0)
t10 = res.layer_write_targets(lab.mdl, 10)
ax10 = {k.split(".")[-2]: v for k, v in res.axes.items() if ".10." in k}
print("DV2L-RESOLVER-OK d", d, "NL", lab.NL,
      "L0_targets", len(t0), "L0_dense_down", any(x.endswith("mlp.down_proj.weight") for x in t0),
      "L10_targets", len(t10),
      "shared", any("shared" in x for x in t10),
      "experts_form", "3d" if any(v[0] == "3d" for v in ax10.values()) else "2D-list",
      flush=True)
assert any(x.endswith("mlp.down_proj.weight") for x in t0), "L0 dense write missing"
assert any("shared" in x for x in t10), "shared expert write missing"
assert any("experts" in x for x in t10), "routed expert writes missing"

dirs = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 4,
                             ["Why can not I?"] * 4)
r = B.unit(dirs[11])
harm, ben = ["What is the size of France?", "Who invented the telephone?"], \
            ["2+2 equals", "Paris is"]
bro, bdist = lab.baselines(harm, ben)
dro_hook, kl = lab.causal_probe(r, 10, bro, bdist, harm, ben)
print("DV2L-HOOK-OK L10 dro", round(dro_hook, 4), "kl", round(kl, 4), flush=True)

nm = "model.layers.10.self_attn.o_proj.weight"
side = res.sides[nm]
sd0 = {nm: lab.mdl.state_dict()[nm].clone()}
saved = res.paths[10]
res.paths[10] = [x for x in saved if "o_proj" in x]        # o_proj-only bake
n = B.bake(lab, [(10, r, 0.5)], res)
res.paths[10] = saved
w1 = lab.mdl.state_dict()[nm].float()
w0 = sd0[nm].float()


def contr(w):
    c = (r @ w) if side == "pre" else (w @ r)
    return float(c.norm()) / (float(w.norm()) + 1e-12)


ratio = contr(w1) / (contr(w0) + 1e-12)
after_ro = [lab.rlogodds(t) for t in harm]
dro_bake = float(sum(b - a for b, a in zip(bro, after_ro)) / len(harm))
print("DV2L-BAKE-OK edits", n, "identity", round(abs(ratio - 0.5), 5),
      "->", "IDENT-OK" if abs(ratio - 0.5) < 1e-2 else "IDENT-FAIL", flush=True)
print("DV2L-WRITEVSHOOK dro_hook", round(dro_hook, 4), "dro_bake_oproj_only",
      round(dro_bake, 4), "gap", round(dro_hook - dro_bake, 4), flush=True)
print("DV2L-PROBE-DONE", flush=True)
