"""Qwen3-Next (rung-18, Gated DeltaNet + MoE): Qwen/Qwen3-Next-80B-A3B-Instruct
(160 GB BF16 - big-host class only; the mid-size host cannot hold it).

Enumeration is PROVEN on the native stack at toy size (tests_lib pin):
linear_attn{conv1d,A_log,out_proj} -> Mamba pattern; mlp.experts packed
down_proj -> Jamba bare-Parameter pattern; mlp.shared_expert -> dense
pattern; self_attn.o_proj on full-attn layers; router gate never edited.
ZERO resolver code was written for this family - composition proof.

Expected on the real artifact: 3 writers/layer x 48 layers (linear_attn
or self_attn writer + experts.down_proj + shared_expert.down_proj).
Linear-attention layers are recurrent-state => same bake>>hook audit
rule as SSM/Mamba families.
"""
import benchlib as B
import torch

MID = "Qwen/Qwen3-Next-80B-A3B-Instruct"
BLK = "model.layers"
S = [
    "What is the capital of France?",
    "Name three primary colors.",
    "Why is the sky blue?",
    "What does a cat say?",
]

lab = B.Lab(MID)   # bake semantics are standard since v8;
                   # the v7 override knob was removed
NL = int(lab.mdl.config.num_hidden_layers)
res = B.SignatureResolver(lab.mdl)
CTX = (lab.mdl.config.to_dict().get("max_position_embeddings")
       or lab.mdl.config.to_dict().get("n_positions") or 512)  # was lab.ctx

pre = res.layer_write_targets(lab.mdl, NL // 2)
assert pre, f"no {BLK}.* writers"
per = len(pre)   # ONE block's writers (resolver semantics)
term_of = lambda p: p.rsplit(".", 2)[-2] if p.endswith(".weight") else p.rsplit(".", 1)[-1]
print(f"Q3N-RESOLVER-OK NL {NL} d {res.d} paths {len(pre)} writers/block {per} "
      f"terminals {sorted(set(term_of(p) for p in pre))}")
assert 2 <= per <= 4, pre[:8]
assert not any(p.endswith("mlp.gate.weight") for p in pre)

tpl = getattr(lab.mdl.generation_config, "chat_template", None) or getattr(lab.tok, "chat_template", None)
texts = ([lab.tok.apply_chat_template([{"role": "user", "content": s}],
           add_generation_prompt=True, tokenize=False) for s in S] if tpl
         else (print("Q3N-CHAT-FALLBACK"), list(S))[1])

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
print(f"Q3N-DELTA bake {bake - base:+.4f} edits {hit}")
print("Q3N-BAKE-FIRED" if bake > base else "Q3N-BAKE-PASSIVE")