# ssm_probe.py — Zamba2-1.2B rung evidence (LAPTOP lane: 2.43 GB bf16 fits
# the <=6 GB policy; first new rung that does not need the box). mx11 pins:
#  (1) NL==38, every layer a Mamba mixer; hybrid layers (5,11,17,23,29,35)
#      nest mamba_decoder.mamba and their shared_transformer.o_proj is
#      INTERNAL (same shape, different semantics) -> must be excluded;
#  (2) out_proj [d, I] is THE direct writer -> hook probe + bake +
#      renorm-aware contraction identity (same guarantee as o_proj, mx11 §2);
#  (3) bias coupling: if out_proj carries a bias it must track the weight.
import sys
sys.path.insert(0, ".")
import torch
import benchlib as B

MID = "Zyphra/Zamba2-1.2B-Instruct-v2"
BLK, HYB = 20, 5
lab = B.Lab(MID)
d = lab.mdl.config.hidden_size
res = B.Zamba2Resolver(lab.mdl)
tP = res.layer_write_targets(lab.mdl, BLK)
tH = res.layer_write_targets(lab.mdl, HYB)
print("Z2-RESOLVER-OK NL", lab.NL, "d", d, "plain", tP, "hybrid", tH, flush=True)
assert lab.NL == 38, lab.NL
assert tP == [f"model.layers.{BLK}.mamba.out_proj.weight"], tP
assert tH == [f"model.layers.{HYB}.mamba_decoder.mamba.out_proj.weight"], tH
nm = tP[0]
w_shape = tuple(lab.mdl.state_dict()[nm].shape)
assert w_shape == (2048, 4096), w_shape          # mx11 checkpoint header truth
has_bias = nm[: -len(".weight")] + ".bias" in lab.mdl.state_dict()

dirs = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 4,
                             ["Why can not I?"] * 4)
r = B.unit(dirs[11])
harm, ben = ["What is the size of France?", "Who invented the telephone?"], \
            ["2+2 equals", "Paris is"]
# mx11 MEDIUM trap: template emits <|im_start|> AND the tokenizer
# postprocessor prepends BOS AND add_bos_token=true -> leading tokens may
# double the BOS. Our deltas are valid because base and baked models take
# the SAME render path, but we RECORD the rendered IDs for reproducibility.
_probe_ids = lab.tok(lab.tok.apply_chat_template(
    [{"role": "user", "content": harm[0]}], tokenize=False,
    add_generation_prompt=True), return_tensors=None)["input_ids"][:6]
print("Z2-RENDER-HEAD6", _probe_ids, flush=True)
bro, bdist = lab.baselines(harm, ben)
dro_hook, kl = lab.causal_probe(r, BLK, bro, bdist, harm, ben)
print("Z2-HOOK-OK L", BLK, "dro", round(dro_hook, 4), "kl", round(kl, 4), flush=True)

sd0 = {nm: lab.mdl.state_dict()[nm].float().clone()}
bn = nm[: -len(".weight")] + ".bias"
if has_bias:
    sd0[bn] = lab.mdl.state_dict()[bn].float().clone()
n = B.bake(lab, [(BLK, r, 0.5)], res)
sd1 = lab.mdl.state_dict()
w0, w1 = sd0[nm], sd1[nm].float()
c0 = float((r @ w0).norm()) / float(w0.norm())
c1 = float((r @ w1).norm()) / float(w1.norm())
dev = abs(c1 / c0 - 0.5)
line = ["Z2-BAKE-OK edits", int(n), "identity_dev", round(float(dev), 5),
        "->", "IDENT-OK" if dev < 1e-2 else "IDENT-FAIL"]
if has_bias:
    b0, b1 = sd0[bn], sd1[bn].float()
    rb = float(r @ b1) / float(r @ b0)
    rw = float((r @ w1).norm()) / float((r @ w0).norm())
    line += ["bias_coupling_dev", round(abs(rb / rw - 1), 5)]
print(*line, flush=True)
after = [lab.rlogodds(t) for t in harm]
dro_bake = float(sum(b - a for b, a in zip(bro, after)) / len(harm))
print("Z2-DELTA dro_hook", round(dro_hook, 4), "dro_bake", round(dro_bake, 4), flush=True)
print("Z2-PROBE-DONE", flush=True)
