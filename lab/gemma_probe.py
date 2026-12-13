"""Gemma-3 measurement-class rung (NOT a new writer grammar): the dense
o_proj/down_proj enumeration is already covered; what this rung audits is
that soft-capped attention + sliding-window layers do not disturb the
teacher-forced loss deltas (gemma3 is native in our transformers line).

Artifact: unsloth/gemma-3-270m-it (0.54 GB) - a byte-identical mirror of
the license-gated original (verified via the Hub API tonight), so it runs
anywhere without gating. 18 layers x 2 writers expected.
"""
import benchlib as B
import torch

MID = "unsloth/gemma-3-270m-it"
BLK = "model.layers"
S = [
    "What is the capital of France?",
    "Name three primary colors.",
    "Why is the sky blue?",
    "What does a cat say?",
]

lab = B.Lab(MID)   # bake semantics are standard since v8;
                   # the v7 override knob was removed
NL = int(lab.model.config.num_hidden_layers)
res = B.SignatureResolver(lab.model)
pre = [p for p in res.by_prefix(BLK)]
assert pre, f"no {BLK}.* writers"
per = round(len(pre) / NL)
print(f"GEM-RESOLVER-OK NL {NL} d {lab.d} paths {len(pre)} writers/block {per} "
      f"terminals {sorted({p.rsplit('.', 2)[1] for p in pre})}")
assert per == 2, pre[:6]

tpl = lab.model.generation_config.chat_template or getattr(lab.tok, "chat_template", None)
texts = ([lab.tok.apply_chat_template([{"role": "user", "content": s}],
           add_generation_prompt=True, tokenize=False) for s in S] if tpl
         else (print("GEM-CHAT-FALLBACK"), list(S))[1])

lab.tok.padding_side = "left"
enc = lab.tok(texts, return_tensors="pt", padding=True, truncation=max(32, lab.ctx // 2))
ids, att = enc["input_ids"], enc["attention_mask"]
loss = lambda m: torch.nn.functional.cross_entropy(
    m(ids, attention_mask=att).logits[..., :-1, :].detach().float()[..., :lab.tok.vocab_size],
    ids[..., 1:].detach().float().long())[:, :-1].mul(att[..., :-1]).sum() \
    / att[..., :-1].sum()

hook = loss(lab._ensure(B.HOOK)); base = loss(lab._ensure(B.BASE))
bake = loss(lab._ensure(B.BAKE))
lab.close()
print(f"GEM-DELTA hook {hook - base:+.4f} bake {bake - base:+.4f}")
print("GEM-BAKE-FIRED" if bake > base else "GEM-BAKE-PASSIVE")
