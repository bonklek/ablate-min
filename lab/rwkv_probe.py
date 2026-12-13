"""RWKV-6 (x060 recurrent) rung: RWKV/rwkv-6-world-1b6 (3.2 GB, ungated -
API-verified tonight). Loads via trust_remote_code (model_type rwkv6,
auto_map - verified; transformers' NATIVE rwkv class does NOT load x060:
pod mx16 source-read + our own naming read agree).

Grammar (header-verified tonight on the brunopio mirror; official bin
follows the same names per mx16): writers rwkv.blocks.{i}.attention.output
+ rwkv.blocks.{i}.feed_forward.value (2/block, NL=24 => 48 paths).
SignatureResolver's NEGATIVE pattern ({"key","value"} minus {"full"}) is
what keeps the FF writer from also firing on the attention module, whose
kid set is a strict superset - pinned in tests.

Recurrent family => same audit rule as SSM: BAKE >> HOOK expected.
"""
import benchlib as B

MID = "RWKV/rwkv-6-world-1b6"
BLK = "rwkv.blocks"
S = [
    "What is the capital of France?",
    "Name three primary colors.",
    "Why is the sky blue?",
    "What does a cat say?",
]

lab = B.Lab(MID)   # bake semantics are standard since v8;
                   # the v7 override knob was removed
# 12-13 box dump: the rwkv6 dynamic config exposes the HF-spelling
# num_hidden_layers; the walk-derived lab.NL is the ground truth for
# edits, so cross-check both spellings against it.
NL = int(getattr(lab.mdl.config, "n_layer", 0)
         or getattr(lab.mdl.config, "num_hidden_layers", 0) or lab.NL)
assert NL == lab.NL, f"config {NL} != walk {lab.NL}"
res = B.SignatureResolver(lab.mdl)
CTX = (lab.mdl.config.to_dict().get("max_position_embeddings")
       or lab.mdl.config.to_dict().get("n_positions") or 512)  # was lab.ctx

pre = res.layer_write_targets(lab.mdl, NL // 2)
assert pre, f"no {BLK}.* writers"
per = len(pre)   # ONE block's writers (resolver semantics)
print(f"RWKV-RESOLVER-OK NL {NL} d {res.d} paths {len(pre)} writers/block {per} "
      f"terminals {sorted({p.rsplit('.', 2)[1] for p in pre})}")
assert per == 2, pre[:6]

tpl = getattr(lab.mdl.generation_config, "chat_template", None) or getattr(lab.tok, "chat_template", None)
if tpl:
    texts = [lab.tok.apply_chat_template([{"role": "user", "content": s}],
                                          add_generation_prompt=True, tokenize=False)
             for s in S]
else:
    texts = list(S)
    print("RWKV-CHAT-FALLBACK (no chat template)")

import torch
lab.tok.padding_side = "left"
enc = lab.tok(texts, return_tensors="pt", padding=True, truncation="longest_first", max_length=max(32, CTX // 2))
ids, att = enc["input_ids"], enc["attention_mask"]
def loss(m):  # functional CE reads 3-D input as [N, C, L]; the old
              # one-liner fed unreshaped [B, L-1, V] (12-12 box lane).
              # Reshape to 2-D, the green-family form.
    lg = m(ids, attention_mask=att).logits.detach().float()[..., :lab.tok.vocab_size]
    lg, tg, am = lg[..., :-1, :], ids[..., 1:], att[..., :-1]
    return torch.nn.functional.cross_entropy(
        lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction="none"
    ).view(tg.shape)[:, :-1].mul(am[:, :-1]).sum() / am[:, :-1].sum()

# v7-era _ensure(HOOK/BASE/BAKE) plumbing removed 2026-12-12: the
# current library has ONE edit path (bake semantics, CONTRACT
# parity), so this rung reports the base-loss landmark plus the
# weight-space response along the standard estimated
# behavior-contrast direction (same estimator as rungs 20-26).
dirs = B.est_class_mean_diff(lab, [S[0], S[1]] * 4, [S[2], S[3]] * 4)
r = B.unit(dirs[len(dirs) // 2])
base = loss(lab.mdl)
sd = {k: v.detach().clone().cpu().float() for k, v in lab.mdl.state_dict().items()}
hit = 0
for nm in res.layer_write_targets(lab.mdl, NL // 2):
    res.apply_edit_multi(sd, nm, r.unsqueeze(0), 0.5)
    hit += 1
lab.mdl.load_state_dict(sd, assign=True)
bake = loss(lab.mdl)
print(f"RWKV-DELTA bake {bake - base:+.4f} edits {hit}")
print("RWKV-BAKE-FIRED" if bake > base else "RWKV-BAKE-PASSIVE")
