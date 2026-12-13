"""Mamba-2 pure (rung-13): AntonV/mamba2-130m-hf (516 MB, ungated - mx17 +
API check). Root backbone.layers (NOT model.*); writer mixer.out_proj
(A_log naming confirmed in OUR 5.27 tree - mx17's v5.9 A-claim corrected).
Recurrent: bake >> hook expected."""
import benchlib as B
import torch

MID = "AntonV/mamba2-130m-hf"
BLK = "backbone.layers"
S = [
    "What is the capital of France?",
    "Name three primary colors.",
    "Why is the sky blue?",
    "What does a cat say?",
]

lab = B.Lab(MID)   # bake semantics are standard since v8;
                   # the v7 override knob was removed
NL = int(lab.model.config.n_layer)
res = B.SignatureResolver(lab.model)
pre = [p for p in res.by_prefix(BLK)]
assert pre, f"no {BLK}.* writers"
term_of = lambda p: p.rsplit(".", 2)[-2] if p.endswith(".weight") else p.rsplit(".", 1)[-1]
print(f"MAM-RESOLVER-OK NL {NL} d {lab.d} paths {len(pre)} "
      f"terminals {sorted(set(term_of(p) for p in pre))}")

tpl = lab.model.generation_config.chat_template or getattr(lab.tok, "chat_template", None)
texts = ([lab.tok.apply_chat_template([{"role": "user", "content": s}],
           add_generation_prompt=True, tokenize=False) for s in S] if tpl
         else (print("MAM-CHAT-FALLBACK"), list(S))[1])

lab.tok.padding_side = "left"
enc = lab.tok(texts, return_tensors="pt", padding=True, truncation=max(32, lab.ctx // 2))
ids, att = enc["input_ids"], enc["attention_mask"]
SHIFT = True
def loss(m):
    lg = m(ids, attention_mask=att).logits.detach().float()[..., :lab.tok.vocab_size]
    if SHIFT:
        lg, tg, am = lg[..., :-1, :], ids[..., 1:], att[..., :-1]
    else:  # MLM-native: same-position CE (bidirectional: family-internal deltas only)
        lg, tg, am = lg, ids, att
    return torch.nn.functional.cross_entropy(
        lg.reshape(-1, lg.shape[-1]), tg.reshape(-1)
    ).view(tg.shape)[:, :-1].mul(am[:, :-1]).sum() / am[:, :-1].sum()

hook = loss(lab._ensure(B.HOOK)); base = loss(lab._ensure(B.BASE))
bake = loss(lab._ensure(B.BAKE))
lab.close()
print(f"MAM-DELTA hook {hook - base:+.4f} bake {bake - base:+.4f}")
print("MAM-BAKE-FIRED" if bake > base else "MAM-BAKE-PASSIVE")
