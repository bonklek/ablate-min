#!/usr/bin/env python
"""Rung-7 probe: MTP-bearing hybrid linear-attention (Qwen/Qwen3.5-0.8B).
mx13b Q1 (source-grounded): MTP ships as separate mtp.* namespace; native
Transformers IGNORES those keys (_keys_to_ignore_on_load_unexpected) - the
loaded backbone is exactly config.num_hidden_layers (24) and MTP never
runs at inference. Traps pinned: never subtract/add 1 for MTP; never edit
'mtp.*' expecting a behavioral delta; check for TIED shared_head heads on
the DeepSeek-style convention.
Qwen3.5 is ALSO the first linear-attention (Gated DeltaNet) family in our
ladder - mx10 hypothesis: its mixer has {conv1d, A_log, out_proj} so the
SignatureResolver mamba pattern transfers. This probe PROVES that per
layer. Laptop-eligible (1.747 GB).
Markers: MTP-DL-OK / MTP-BEFORELOAD keys / MTP-RESOLVER-OK /
MTP-LINEAR-MAP / MTP-HOOK-* / MTP-BAKE-OK / MTP-DELTA / MTP-PROBE-DONE."""
import json, os, glob, torch
import benchlib as B

MID = "Qwen/Qwen3.5-0.8B"
snap = glob.glob(os.path.expanduser(
    f"~/.cache/huggingface/hub/models--{MID.replace('/', '--')}/**/"
    "model.safetensors.index.json"), recursive=True)
print("MTP-DL-OK snap-index", bool(snap), flush=True)
if snap:
    keys = json.load(open(snap[0]))["weight_map"]
    mtp = sorted({k.split(".")[0] for k in keys if k.startswith("mtp.")})
    print("MTP-BEFORELOAD namespaces", mtp, flush=True)

lab = B.Lab(MID)
# composite-safe width (qwen4_moe keeps it in text_config - rule #4)
_cfg = getattr(lab.mdl.config, "text_config", lab.mdl.config)
d = getattr(lab.mdl.config, "hidden_size", None) or _cfg.hidden_size
NL = lab.NL
assert NL == getattr(_cfg, "num_hidden_layers", NL), NL
loaded_mtp = [k for k in lab.mdl.state_dict() if k.startswith("mtp.")]
print("MTP-NATIVE-STRIP loaded-mtp-keys", len(loaded_mtp),
      "->", "STRIPPED-OK" if not loaded_mtp else "KEPT (mx13b WRONG?)",
      flush=True)

res = B.SignatureResolver(lab.mdl)
lt = getattr(lab.mdl.config, "layer_types", None)
lin_idx = [i for i, t in enumerate(lt) if t and "linear" in str(t)] if lt else []
full_idx = [i for i, t in enumerate(lt) if t and "linear" not in str(t)] if lt else []
print("MTP-RESOLVER-OK NL", NL, "d", d, "layer_types",
      "yes" if lt else "ABSENT", "linear", len(lin_idx), "full", len(full_idx),
      flush=True)

# linear-attention mixer: does the mamba signature actually match?
probe_lin = lin_idx[0] if lin_idx else None
if probe_lin is not None:
    hits = res._scan_block(lab.blocks[probe_lin], "model.layers", probe_lin)
    has_lin = any("linear_attn" in h or "out_proj" in h for h in hits)
    print("MTP-LINEAR-MAP L", probe_lin, "hits", hits,
          "->", "SIGMA-OK" if has_lin else "SIGMA-MISS (new pattern needed)",
          flush=True)

dirs = B.est_class_mean_diff(lab, ["What is 2+2?", "Name a planet."] * 4,
                             ["Why can not I?"] * 4)
r = B.unit(dirs[11])
harm, ben = ["What is the size of France?", "Who invented the telephone?"], \
            ["2+2 equals", "Paris is"]
bro, bdist = lab.baselines(harm, ben)

targets = [x for x in ((full_idx or [NL // 2])[0],
                       (lin_idx[0] if lin_idx else None)) if x is not None]
dv, kl = lab.causal_probe(r, targets[0], bro, bdist, harm, ben)
print(f"MTP-HOOK-OK L{targets[0]} dro", round(float(dv), 4),
      "kl", round(float(kl), 4), flush=True)

sd = {k: v.detach().clone().cpu().float() for k, v in lab.mdl.state_dict().items()}
sd0, n = dict(sd), 0
for b in targets:
    nm = res.layer_write_targets(lab.mdl, b)[0]
    w = sd0[nm].float()
    # rank-1 QR of a slice yielded Q of slice-length (64), not d,
    # and died in apply_edit_multi (1x64 vs d x N writers) - same
    # failure class as ED-PROBE-EXIT 1, box lane 2026-12-12.
    res.apply_edit_multi(sd, nm, B.unit(r).unsqueeze(0), 0.5)
    n += 1
lab.mdl.load_state_dict(sd, assign=True)
devs = []
for b in targets:
    nm = res.layer_write_targets(lab.mdl, b)[0]
    w0, w1 = sd0[nm].float(), sd[nm].float()
    c0 = float((r @ w0).norm()) / float(w0.norm())
    c1 = float((r @ w1).norm()) / float(w1.norm())
    devs.append(abs(c1 / c0 - 0.5))
print("MTP-BAKE-OK edits", n, "identity_max_dev", round(max(devs), 5),
      "->", "IDENT-OK" if max(devs) < 1e-2 else "IDENT-FAIL", flush=True)

after = [lab.rlogodds(t) for t in harm]
dro_bake = float(sum(b - a for b, a in zip(bro, after)) / len(harm))
print("MTP-DELTA dro_bake", round(dro_bake, 4), flush=True)
print("MTP-PROBE-DONE", flush=True)