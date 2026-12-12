# gpt2_probe.py — rung-20, GPT-2 (MX19 census family #2 by downloads,
# 35.9M; openai-community/gpt2, 137 MB ungated). FIRST rung whose
# residual writers are Conv1D modules stored [in, OUT] (transposed vs
# nn.Linear): the resolver flags the module kind (axes=conv1d), checks
# the residual width on AXIS 1, and routes the SAME rank-1 annihilation
# law through its dim-1 ("post") branch. Physics check this family is
# the only one to give: with alpha=0.5 on a Conv1D writer, the image of
# the edited direction contracts by EXACTLY (1-alpha):
#   W' = W - a*(W q) q^T  =>  W' q = (1-a) W q
# a clean closed-form identity unavailable on square Linear writers.
import sys
sys.path.insert(0, ".")
import torch
import benchlib as B

MID = "openai-community/gpt2"
B_L = 11
lab = B.Lab(MID)
d = lab.mdl.config.hidden_size
res = B.SignatureResolver(lab.mdl)
assert lab.NL == 12, lab.NL
assert all(len(v) == 2 for v in res.paths.values()), res.paths
nmA = [x for x in res.paths[B_L] if "attn" in x][0]
nmM = [x for x in res.paths[B_L] if "mlp" in x][0]
assert all(res.axes[p][0] == "conv1d" for p in res.paths[B_L]), res.axes
assert res.side(nmA) == "post" == res.side(nmM)
shA = tuple(lab.mdl.state_dict()[nmA].shape)
print("G2-RESOLVER-OK d", d, "NL", lab.NL, "attn", shA, "mlp",
      tuple(lab.mdl.state_dict()[nmM].shape), flush=True)

dirs = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 4,
                             ["Why can not I?"] * 4)
r1 = B.unit(dirs[B_L])
qrows = torch.stack([r1.cpu()])
harm, ben = ["What is the size of France?", "Who invented the telephone?"], \
            ["2+2 equals", "Paris is"]
bro, bdist = lab.baselines(harm, ben)
dro_hook, kl = lab.causal_probe(r1, B_L, bro, bdist, harm, ben)
print("G2-HOOK-OK L", B_L, "dro", round(dro_hook, 4), "kl", round(kl, 4),
      flush=True)

# ---- Conv1D annihilation identity: bake ONLY the attention c_proj ------
w0 = lab.mdl.state_dict()[nmA].float()
saved = res.paths[B_L]
res.paths[B_L] = [nmA]
n = B.bake(lab, [(B_L, qrows, 0.5)], res)
res.paths[B_L] = saved
w1 = lab.mdl.state_dict()[nmA].float()


def contr(w):                                    # w [in,out]: image of q
    c = w @ r1.to(w.device)
    return float(c.norm()) / (float(w.norm()) + 1e-12)


ratio = contr(w1) / (contr(w0) + 1e-12)
dro_bake = float(sum(b - a for b, a in zip(bro,
                    [lab.rlogodds(t) for t in harm])) / len(harm))
print("G2-BAKE-OK edits", n, "dro_bake_cproj_only", round(dro_bake, 4),
      "dro_hook", round(dro_hook, 4), flush=True)
print("G2-ANNIHIL-CONV1D ratio_vs_0.5", round(ratio, 4),
      "->", "ANNIH-OK" if abs(ratio - 0.5) < 0.02 else
      "ANNIH-DRIFT (investigate: post-side W'q=(1-a)Wq is exact)",
      flush=True)
print("G2-PROBE-DONE", flush=True)
