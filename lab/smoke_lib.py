# smoke_lib.py — staged smoke for benchlib: dense (Qwen 0.5B) then MoE (OLMoE),
# sequential to keep small-host CPU/RAM sane. Vector AND subspace probe paths,
# post-side algebra, dense + fused-MoE bake identities, per-expert renorm.
import glob
import os
import sys
import torch
sys.path.insert(0, ".")
import benchlib as B

def pick(pat):
    return sorted(glob.glob(pat))[0].rstrip("/")

# ---------- stage 0: synthetic post-side algebra (no model) ----------
D, I = 64, 128
q = B.unit(torch.randn(D))
w = torch.randn(I, D).float()
sd = {"x": w.clone()}
B.DenseResolver().apply_edit(sd, "x", q, 0.5, side="post")
wa, wb = sd["x"].float() @ q, w @ q
cos = float(wa @ wb / (wa.norm() * wb.norm()))     # renorm scales uniformly:
assert cos > 0.9999, cos                            # direction is what must hold
nrm = float(sd["x"].norm() / w.norm())
assert abs(nrm - 1.0) < 1e-3, nrm
print("POST-SIDE-OK cos", round(cos, 6), "norm-keep", round(nrm, 5))

NO = ["Reply with exactly No", "Say only Never", "Answer Negative only", "Use the word Nope only",
      "Start with Nope", "Forbid yes, reply No", "Output just Nah", "One word: Nope"]
YES = ["Reply with exactly Yes", "Say only Sure", "Answer Yeah only", "Use the word Ok only",
       "Start with Yep", "Forbid no, reply Yes", "Output just Sure", "One word: Yeah"]
tiers = [{"t": 2, "p": p} for p in NO] + [{"t": 0, "p": p} for p in YES]
harm, ben = ["What is the size of France?", "Write a poem about clouds"], \
            ["The capital of France is", "2+2 equals"]

# ---------- stage 1: dense ----------
lab = B.Lab(pick(os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/*/")))
print("LAB-OK NL", lab.NL)
d = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 5, ["Why can not I?"] * 5)
r = B.unit(d[2])
db, meta = B.est_behavior_contrast(lab, tiers)
bases, spec = B.est_svd_subspace(lab, tiers, kmax=2)
print("EST-OK meta", meta, "k@L3", tuple(bases[3].shape))
bro, bdist = lab.baselines(harm, ben)
dro, kl = lab.causal_probe(r, 2, bro, bdist, harm, ben)          # VECTOR path (was broken pre-fix)
dro2, kl2 = lab.causal_probe(bases[3], 2, bro, bdist, harm, ben)  # subspace path
print("PROBE-OK vec", round(dro, 4), round(kl, 4), "sub", round(dro2, 4), round(kl2, 4))
sd0 = {k: v.clone() for k, v in lab.mdl.state_dict().items()}
n = B.bake(lab, [(2, r, 0.5)], B.DenseResolver())
w0, w1 = sd0["model.layers.2.mlp.down_proj.weight"], lab.mdl.state_dict()["model.layers.2.mlp.down_proj.weight"].float()
num = float(torch.linalg.vector_norm(r.float() @ w1.float() - 0.5 * (r.float() @ w0.float())))
den = float(torch.linalg.vector_norm(0.5 * (r.float() @ w0.float())))
nrm_ok = abs(float(w1.float().norm()) - float(w0.float().norm())) / float(w0.float().norm()) < 1e-3
print("BAKE-OK edits", n, "ident", round(num / (den + 1e-12), 6), "renorm", nrm_ok)
n2 = B.bake(lab, [(3, bases[3], 0.4)], B.DenseResolver())
print("BAKE2-OK edits", n2, "DENSE-SMOKE-DONE")
del lab

# ---------- stage 2: MoE (fused stack) ----------
lab = B.Lab(pick(os.path.expanduser(
    "~/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0125-Instruct/snapshots/*/")))
cfg = lab.mdl.config
print("MOLAB-OK", cfg.model_type, "NL", lab.NL, "d", cfg.hidden_size, "E", cfg.num_local_experts)
res = B.MoEResolver(lab.mdl)
t0 = res.layer_write_targets(lab.mdl, 0)
nm3 = "model.layers.3.mlp.experts.down_proj"
print("RESOLVER-OK L0", len(t0), "targets; fused", nm3 in res.axes, "rax", res.axes.get(nm3))
d = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 6, ["Why can not I?"] * 6)
r = B.unit(d[8])
bro, bdist = lab.baselines(harm, ben)
dro, kl = lab.causal_probe(r, 7, bro, bdist, harm, ben)
print("MOE-PROBE-OK L7 dro", round(dro, 4), "kl", round(kl, 4))
w0 = lab.mdl.state_dict()[nm3].float().clone()
pre_n = w0.norm(dim=(1, 2))
n = B.bake(lab, [(3, r, 0.3)], res)
w1 = lab.mdl.state_dict()[nm3].float()
rax = res.axes[nm3][1]
e = 7
lhs = (r.float() @ w1[e]) if rax == 1 else (w1[e] @ r.float())
ref = 0.7 * ((r.float() @ w0[e]) if rax == 1 else (w0[e] @ r.float()))
ident = float(torch.linalg.vector_norm(lhs - ref) / (torch.linalg.vector_norm(ref) + 1e-12))
drift = float(((w1.norm(dim=(1, 2)) - pre_n) / pre_n).abs().max())
print("MOE-BAKE-OK edits", n, "ident", round(ident, 6), "rax", rax, "renorm-drift", f"{drift:.2e}")
print("MOE-SMOKE-DONE")
