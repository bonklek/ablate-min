"""TinyDeepSeek rung-3b (MLA, small): FreedomIntelligence/TinyDeepSeek-
0.5B-base (1.06 GB BF16, ungated - MX18 + API). THE cheap MLA evidence
artifact: 26 layers, kv_lora_rank 256, q_lora_rank null, all-dense FFN
(first_k_dense_replace=27) => MLA isolated from routing effects.

Loads via trust_remote_code (custom modeling file; our Lab ladder).
Writers: self_attn.o_proj + mlp.down_proj per layer = 52. The o_proj hit
requires the MLA pattern added this lap - the dense {q,k,v,o} quad
matches NOTHING on MLA attention (MX18 catch, real-model pinned).
"""
import benchlib as B
import torch

MID = "FreedomIntelligence/TinyDeepSeek-0.5B-base"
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
# layer_write_targets returns ONE block's writers (resolver semantics
# since 230b239): per is the count itself, not a share of the model.
# The round(len/NL) formula printed 0 on every probe and hard-failed
# every per==2 assert (12-12 TDS box lane).
per = len(pre)
terms = sorted({p.rsplit(".", 2)[-2] for p in pre})
print(f"TDS-RESOLVER-OK NL {NL} d {res.d} paths {len(pre)} writers/block {per} "
      f"terminals {terms}")
assert per == 2 and "o_proj" in terms, pre[:6]

tpl = getattr(lab.mdl.generation_config, "chat_template", None) or getattr(lab.tok, "chat_template", None)
texts = ([lab.tok.apply_chat_template([{"role": "user", "content": s}],
           add_generation_prompt=True, tokenize=False) for s in S] if tpl
         else (print("TDS-CHAT-FALLBACK"), list(S))[1])

lab.tok.padding_side = "left"
enc = lab.tok(texts, return_tensors="pt", padding=True, truncation="longest_first", max_length=max(32, CTX // 2))
ids, att = enc["input_ids"], enc["attention_mask"]
def loss(m):  # functional CE reads 3-D input as [N, C, L] with target
              # [N, L]; the old one-liner fed UNRESHAPED [B, L-1, V] and
              # made torch read the VOCAB dim as L (12-12 box lane:
              # "Expected target size [4, 128000]"). Reshape to 2-D,
              # exactly the green-family form (falcon/bert probes).
              # NO vocab slice here: TinyDeepSeek's chat-template tokens
              # (id 128804) sit ABOVE the tokenizer-declared 128000, so
              # the head must keep its full width, and out-of-head
              # targets are guarded out (in-range mask) rather than
              # crashing CE (12-12 box lane: Target 128804 out of bounds).
    lg = m(ids, attention_mask=att).logits.detach().float()
    lg, tg, am = lg[..., :-1, :], ids[..., 1:], att[..., :-1]
    V = lg.shape[-1]
    keep = ((tg >= 0) & (tg < V)).float()
    tg2 = tg.clamp(0, V - 1)
    return torch.nn.functional.cross_entropy(
        lg.reshape(-1, V), tg2.reshape(-1), reduction="none"
    ).view(tg.shape)[:, :-1].mul(am[:, :-1]).mul(keep[:, :-1]).sum() \
        / am[:, :-1].mul(keep[:, :-1]).sum().clamp(min=1)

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
print(f"TDS-DELTA bake {bake - base:+.4f} edits {hit}")
print("TDS-BAKE-FIRED" if bake > base else "TDS-BAKE-PASSIVE")
