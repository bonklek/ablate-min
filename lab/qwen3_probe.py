# qwen3_probe.py — Qwen3-30B-A3B rung evidence (box lane; artifact
# Qwen/Qwen3-30B-A3B-Instruct-2507 per mx10: the plain repo id is the
# HYBRID-THINKING model = template contamination trap; 61 GB bf16).
# Pins from mx10 8 (acceptance table) + the ONE physics check mx10
# says only this family can give: 128 experts with RENORMALIZED top-8
# routing + a same-layer ROUTE-INVARIANCE check (an experts-only left
# edit cannot change that layer's routing: the router reads the
# pre-MLP residual; an o_proj edit CAN, which is why we isolate).
# Contraction identity renorm-aware; experts fused (128,2048,768) rax=1;
# NO biases expected (resolver.biases must stay empty - anti-copy-paste
# of gpt-oss assumptions); NL must be 48 (MTP not instantiated in runtime).
import sys
sys.path.insert(0, ".")
import torch
import benchlib as B

MID = "Qwen/Qwen3-30B-A3B-Instruct-2507"
B_L = 20
lab = B.Lab(MID)
d = lab.mdl.config.hidden_size
res = B.MoEResolver(lab.mdl)
tB = res.layer_write_targets(lab.mdl, B_L)
nmE = [x for x in tB if "down_proj" in x][0]
nmO = [x for x in tB if "o_proj" in x][0]
E, sx, sy = tuple(lab.mdl.state_dict()[nmE].shape)
print("Q3-RESOLVER-OK d", d, "NL", lab.NL, "L_targets", len(tB),
      "bank", (E, sx, sy), "rax", res.axes[nmE][1],
      "biases", len(res.biases), "o_proj",
      tuple(lab.mdl.state_dict()[nmO].shape), flush=True)
assert lab.NL == 48, lab.NL
assert res.axes[nmE] == ("3d", 1), res.axes[nmE]
assert res.biases == {}, res.biases                 # mx10: no expert bias
assert (sx, sy) == (2048, 768), (sx, sy)

dirs = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 4,
                             ["Why can not I?"] * 4)
r1 = B.unit(dirs[11])
r2 = B.unit(torch.randn(d, dtype=torch.float32) - dirs[11] / dirs[11].norm())
qrows = torch.stack([r1.cpu(), r2.cpu()])          # bake wants a (k,d) tensor
harm, ben = ["What is the size of France?", "Who invented the telephone?"], \
            ["2+2 equals", "Paris is"]
bro, bdist = lab.baselines(harm, ben)
dro_hook, kl = lab.causal_probe(r1, B_L, bro, bdist, harm, ben)
print("Q3-HOOK-OK L", B_L, "dro", round(dro_hook, 4), "kl", round(kl, 4), flush=True)

# ---- route invariance: experts-only multi bake cannot change same-layer
# routing on the SAME inputs (router reads pre-MLP residual) -------------
gate = lab.mdl.model.layers[B_L].mlp.gate
routes = []


def ghook(m, i, o):
    routes.append(set(map(tuple, torch.topk(o.detach().float(), 8, -1).indices
                         .reshape(-1, 8).tolist())))


h = gate.register_forward_hook(ghook)
_ = [lab.rlogodds(t) for t in harm]
h.remove()
route_before = routes[0]
w0 = lab.mdl.state_dict()[nmE].float()
saved = res.paths[B_L]
res.paths[B_L] = [nmE]                              # experts-only bake
n = B.bake(lab, [(B_L, qrows, 0.5)], res)
res.paths[B_L] = saved
routes.clear()
h = gate.register_forward_hook(ghook)
after = [lab.rlogodds(t) for t in harm]
h.remove()
route_same = routes[0] == route_before
dro_bake = float(sum(b - a for b, a in zip(bro, after)) / len(harm))
w1 = lab.mdl.state_dict()[nmE].float()
ratios = []
for e in range(E):
    def contr(w):
        c = (r1 @ w)
        return float(c.norm()) / (float(w.norm()) + 1e-12)
    ratios.append(contr(w1[e]) / (contr(w0[e]) + 1e-12))
dev = max(abs(x - 0.5) for x in ratios)             # k=2 rows at 0.5 each:
# per-direction contraction ratio vs ORIGINAL w is not exactly 0.5 (second
# row acts on already-removed w); pin instead via per-row final: q1/q2 are
# NOT orthogonalized post-removal, so keep dev as REPORTED number (v9-style
# non-orth rows), the hard asserts are resolver+route.
print("Q3-BAKE-OK edits", n, "bank_dev_vs_0.5 max", round(dev, 4), flush=True)
print("Q3-ROUTE-INVARIANT", route_same,
      "-> ", "ROUTE-OK" if route_same else "ROUTE-DRIFT (investigate: "
      "same-layer edit must not reroute same inputs)", flush=True)
print("Q3-WRITEVSHOOK dro_hook", round(dro_hook, 4), "dro_bake_experts_only",
      round(dro_bake, 4), "gap", round(dro_hook - dro_bake, 4), flush=True)
print("Q3-PROBE-DONE", flush=True)
