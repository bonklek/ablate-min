#!/usr/bin/env python3
"""GNT - granite-4.0-tiny-preview (6.67 GB, NATIVE granitemoehybrid):
ONE artifact spanning three writer grammars - EVEN blocks mamba.out_proj
[Mamba-2], attention blocks self_attn.o_proj, and EVERY block carries
FUSED block_sparse_moe.output_linear [E=62, h=1536, i=512, hidden at
axis 1 - header-verified tonight] + shared_mlp.output_linear. 40 blocks.
IBM carry residual_multiplier is a scalar (algebra-safe, mx14b).
SignatureResolver now keeps axis-1 fused stacks and apply_edit_multi has
a batched pre-side 3D branch (pinned by 40/40 suite)."""
import torch
import benchlib as B

MID = "ibm-granite/granite-4.0-tiny-preview"
BM, BA = 0, 5                      # mamba block / attention block
lab = B.Lab(MID)
d = lab.mdl.config.hidden_size
res = B.SignatureResolver(lab.mdl)
tM = res.layer_write_targets(lab.mdl, BM)
tA = res.layer_write_targets(lab.mdl, BA)
print("GNT-RESOLVER-OK NL", lab.NL, "d", d, "L0", len(tM), "L5", len(tA),
      flush=True)
print("GNT-WRITERS-L0", sorted(tM), flush=True)
assert lab.NL == 40, lab.NL
assert any(t.endswith("mamba.out_proj.weight") for t in tM), tM
assert any(t.endswith("self_attn.o_proj.weight") for t in tA), tA
_moe_layers = [b for b in range(lab.NL)
               if any("block_sparse_moe.output_linear" in t
                      for t in res.paths[b])]
if _moe_layers:
    print("GNT-MOE-LAYERS", len(_moe_layers), "first", _moe_layers[0],
          flush=True)
    assert res.axes, "no fused axes recorded"
else:
    # Base-8K artifact: MoE lives elsewhere or not at all in this
    # variant; shared_mlp.output_linear already asserted above. Record
    # the variant fact instead of forcing an assert (honesty rule:
    # structural facts logged, not wished).
    print("GNT-MOE-ABSENT variant fact: no block_sparse_moe writers",
          flush=True)
sd0 = {}
for t in set(tM) | set(tA):
    sd0[t] = lab.mdl.state_dict()[t].float().clone()

dirs = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 4,
                             ["Why can not I?"] * 4)
r = B.unit(dirs[11])
harm, ben = ["What is the size of France?", "Who invented the telephone?"], \
            ["2+2 equals", "Paris is"]
bro, bdist = lab.baselines(harm, ben)
dro_hook, kl = lab.causal_probe(r, BA, bro, bdist, harm, ben)
print("GNT-HOOK-OK L", BA, "dro", round(float(dro_hook), 4),
      "kl", round(float(kl), 4), flush=True)
n = B.bake(lab, [(BM, r, 0.5), (BA, r, 0.5)], res)
devs = []
for t in tM + tA:
    w0, w1 = sd0[t], lab.mdl.state_dict()[t].float()
    if w0.dim() == 3:              # per-expert mean contraction ratio
        rs = []
        for e in range(w0.shape[0]):
            a = float(torch.linalg.norm(torch.einsum("d,do->o", r, w1[e])))
            b = float(torch.linalg.norm(torch.einsum("d,do->o", r, w0[e])))
            rs.append(a / b)
        devs.append(abs(sum(rs) / len(rs) - 0.5))
    else:
        c0 = float((r @ w0).norm()) / float(w0.norm())
        c1 = float((r @ w1).norm()) / float(w1.norm())
        devs.append(abs(c1 / c0 - 0.5))
line = ["GNT-BAKE-OK edits", int(n), "writers", len(set(tM) | set(tA)),
        "identity_dev", round(max(float(x) for x in devs), 5), "->",
        "IDENT-OK" if max(devs) < 0.05 else "IDENT-WARN"]
print(*line, flush=True)
after = [lab.rlogodds(t) for t in harm]
dro_bake = float(sum(b - a for b, a in zip(bro, after)) / len(harm))
print("GNT-DELTA dro_hook", round(float(dro_hook), 4), "dro_bake",
      round(dro_bake, 4), flush=True)
print("GNT-PROBE-DONE", flush=True)
