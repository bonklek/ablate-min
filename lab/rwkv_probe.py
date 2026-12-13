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
NL = int(getattr(lab.model.config, "n_layer", 0) or 0)
assert NL, "no n_layer"
res = B.SignatureResolver(lab.model)
pre = [p for p in res.by_prefix(BLK)]
assert pre, f"no {BLK}.* writers"
per = round(len(pre) / NL)
print(f"RWKV-RESOLVER-OK NL {NL} d {lab.d} paths {len(pre)} writers/block {per} "
      f"terminals {sorted({p.rsplit('.', 2)[1] for p in pre})}")
assert per == 2, pre[:6]

tpl = lab.model.generation_config.chat_template or getattr(lab.tok, "chat_template", None)
if tpl:
    texts = [lab.tok.apply_chat_template([{"role": "user", "content": s}],
                                          add_generation_prompt=True, tokenize=False)
             for s in S]
else:
    texts = list(S)
    print("RWKV-CHAT-FALLBACK (no chat template)")

import torch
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
print(f"RWKV-DELTA hook {hook - base:+.4f} bake {bake - base:+.4f}")
if bake > base:
    print("RWKV-BAKE-FIRED (expected near-zero on recurrent family)")
else:
    print("RWKV-BAKE-PASSIVE")
