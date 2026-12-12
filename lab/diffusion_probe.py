#!/usr/bin/env python3
"""DIF - diffusion text model rung (Dream-v0-Instruct-7B, 15.23 GB,
remote-code). mx15b HIGH: plain Qwen-style grammar (self_attn.o_proj +
mlp.down_proj under model.layers), untied lm_head, is_causal=False
BIDIRECTIONAL attention (modeling_dream.py#L430).

CAVEAT (family-internal comparisons only): under bidirectional attention
teacher-forced lp leaks future tokens into every position's score, so
absolute values are NOT comparable to causal families; base-vs-baked
deltas on the SAME render path stay valid (same argument as the Zamba2
double-BOS audit). LLaDA/MoE variants ride the same patterns; LLaDA's
top-level transformer.ff_out vocab head (name OVERLOADS the per-block
writer, mx15b trap) is excluded structurally by block scoping.
API mirrors the GREEN Zamba2 template exactly."""
import torch
import benchlib as B

MID = "Dream-org/Dream-v0-Instruct-7B"
BLK = 14
lab = B.Lab(MID)
d = lab.mdl.config.hidden_size
res = B.SignatureResolver(lab.mdl)
tB = res.layer_write_targets(lab.mdl, BLK)
print("DIF-RESOLVER-OK NL", lab.NL, "d", d, "writers", tB, flush=True)
assert len(tB) == 2, tB
assert any(t.endswith("self_attn.o_proj.weight") for t in tB), tB
assert any(t.endswith("mlp.down_proj.weight") for t in tB), tB
nm = next(t for t in tB if t.endswith("o_proj.weight"))
w_shape = tuple(lab.mdl.state_dict()[nm].shape)
has_bias = nm[: -len(".weight")] + ".bias" in lab.mdl.state_dict()

dirs = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 4,
                             ["Why can not I?"] * 4)
r = B.unit(dirs[11])
harm, ben = ["What is the size of France?", "Who invented the telephone?"], \
            ["2+2 equals", "Paris is"]
_probe_ids = lab.tok(lab.tok.apply_chat_template(
    [{"role": "user", "content": harm[0]}], tokenize=False,
    add_generation_prompt=True), return_tensors=None)["input_ids"][:6]
print("DIF-RENDER-HEAD6", _probe_ids, flush=True)
bro, bdist = lab.baselines(harm, ben)
dro_hook, kl = lab.causal_probe(r, BLK, bro, bdist, harm, ben)
print("DIF-HOOK-OK L", BLK, "dro", round(float(dro_hook), 4),
      "kl", round(float(kl), 4), flush=True)

sd0 = {t: lab.mdl.state_dict()[t].float().clone() for t in tB}
bns = [t[: -len(".weight")] + ".bias" for t in tB
       if t[: -len(".weight")] + ".bias" in lab.mdl.state_dict()]
for t in bns:
    sd0[t] = lab.mdl.state_dict()[t].float().clone()
n = B.bake(lab, [(BLK, r, 0.5)], res)
sd1 = lab.mdl.state_dict()
devs = []
for t in tB:
    w0, w1 = sd0[t], sd1[t].float()
    c0 = float((r @ w0).norm()) / float(w0.norm())
    c1 = float((r @ w1).norm()) / float(w1.norm())
    devs.append(abs(c1 / c0 - 0.5))
line = ["DIF-BAKE-OK edits", int(n), "identity_dev",
        round(max(float(x) for x in devs), 5), "->",
        "IDENT-OK" if max(devs) < 1e-2 else "IDENT-FAIL"]
for t in bns:
    b0, b1 = sd0[t], sd1[t].float()
    rb = float(r @ b1) / float(r @ b0)
    rw = float((r @ w1).norm()) / float((r @ w0).norm())
    line += ["bias_coupling_dev", round(abs(rb / rw - 1), 5)]
print(*line, flush=True)
after = [lab.rlogodds(t) for t in harm]
dro_bake = float(sum(b - a for b, a in zip(bro, after)) / len(harm))
print("DIF-DELTA dro_hook", round(float(dro_hook), 4), "dro_bake",
      round(dro_bake, 4), flush=True)
print("DIF-PROBE-DONE", flush=True)
