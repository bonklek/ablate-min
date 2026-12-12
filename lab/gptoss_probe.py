# gptoss_probe.py — rung evidence for the gpt-oss family on the DENSE bf16
# artifact (unsloth/gpt-oss-20b-BF16, owner-verified 41.9 GB via HfApi).
# Runs on the big host (the small host cannot hold it). Tests the ARCH
# hypothesis that the EXISTING MoEResolver fused branch absorbs gpt-oss
# with zero new classes, plus mx7's policy items: hook liveness counters
# (register != live), in-first sibling inference on real weights, and the
# renorm-aware contraction identity (r_dir/r_perp == 1-alpha, NOT raw 0.7 -
# the assert-semantics lesson from tests_lib).
import sys
sys.path.insert(0, ".")
import torch
import benchlib as B

MID = "unsloth/gpt-oss-20b-BF16"
lab = B.Lab(MID)
d = lab.mdl.config.hidden_size
res = B.MoEResolver(lab.mdl)
t12 = res.layer_write_targets(lab.mdl, 12)
ax12 = {k.split(".")[-2]: v for k, v in res.axes.items() if ".12." in k}
print("GOSS-RESOLVER-OK d", d, "NL", lab.NL, "L12 targets", len(t12),
      "axes", ax12, flush=True)
assert ax12.get("experts") == ("3d", 2), ("sibling inference failed", ax12)

# --- hook liveness (mx7: packed path bypasses router; bf16 must NOT) ---
from collections import defaultdict
cnt = defaultdict(int)
blk = lab.blocks[12]
h1 = blk.register_forward_hook(lambda m, i, o: cnt.__setitem__("block", cnt["block"] + 1))
rtr = getattr(blk.mlp, "router", None)
h2 = rtr.register_forward_hook(lambda m, i, o: cnt.__setitem__("router", cnt["router"] + 1)) \
    if rtr is not None else None
with torch.no_grad():
    lab.mdl(**lab.enc("What is the capital of France?"))
print("GOSS-LIVENESS block", cnt["block"], "router", cnt["router"],
      "router_module_found", rtr is not None, flush=True)
h1.remove()
if h2 is not None:
    h2.remove()

# --- causal probe on real weights, then fused bake + renorm-aware identity --
dirs = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 4,
                             ["Why can not I?"] * 4)
r = B.unit(dirs[13])
harm, ben = ["What is the size of France?"], ["2+2 equals"]
bro, bdist = lab.baselines(harm, ben)
dro, kl = lab.causal_probe(r, 12, bro, bdist, harm, ben)
print("GOSS-PROBE-OK L12 dro", round(dro, 4), "kl", round(kl, 4), flush=True)

sd0 = {k: v.clone() for k, v in lab.mdl.state_dict().items() if ".12." in k}
n = B.bake(lab, [(12, r, 0.3)], res)
nm = [x for x in t12 if "down_proj" in x][0]
w1 = lab.mdl.state_dict()[nm].float()
w0 = sd0[nm]                                     # same full keys, captured pre-bake
rax = res.axes[nm][1]
ratios = []
for e in range(w1.shape[0]):
    def contr(w):
        c = (r @ w) if rax == 1 else (w @ r)
        return float(c.norm()) / (float(w.norm()) + 1e-12)
    ratios.append(contr(w1[e]) / (contr(w0[e]) + 1e-12))
worst = max(abs(x - 0.7) for x in ratios)
print("GOSS-BAKE-OK edits", n, "experts", w1.shape[0],
      "identity_max_dev", round(worst, 5),
      "-> ", "IDENT-OK" if worst < 1e-3 else "IDENT-FAIL", flush=True)
bn = getattr(res, "biases", {}).get(nm)      # mx10: gpt-oss expert BIAS must
if bn:                                       # track the weight's q-shrink
    b0, b1 = sd0[bn], lab.mdl.state_dict()[bn].float()
    dev = max(abs((float(r @ b1[e]) / (float(r @ b0[e]) + 1e-12)) /
                  (float(r @ w1[e]) / (float(r @ w0[e]) + 1e-12)) - 1.0)
              for e in range(w1.shape[0]))
    print("GOSS-BIAS", "max_dev", round(dev, 5),
          "->", "BIAS-OK" if dev < 1e-3 else "BIAS-FAIL", flush=True)
print("GOSS-PROBE-DONE", flush=True)
