"""ModernBERT MLM (rung-16): answerdotai/ModernBERT-base (600 MB, ungated).
Writers attn.Wo + mlp.Wo under OUR 5.27 naming (the pod's v5.9 up/down
renaming does NOT apply here). MLM loss semantics as rung-15."""
import benchlib as B
import torch

MID = "answerdotai/ModernBERT-base"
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
term_of = lambda p: p.rsplit(".", 2)[-2] if p.endswith(".weight") else p.rsplit(".", 1)[-1]
print(f"MBR-RESOLVER-OK NL {NL} d {res.d} paths {len(pre)} "
      f"terminals {sorted(set(term_of(p) for p in pre))}")

# MLM-native classes (ModernBertForMaskedLM) carry no generation_config
# attribute at all - the old direct access raised AttributeError before
# the getattr default could save it (12-12 box lane). Walk it safely.
tpl = getattr(getattr(lab.mdl, "generation_config", None), "chat_template", None) \
    or getattr(lab.tok, "chat_template", None)
texts = ([lab.tok.apply_chat_template([{"role": "user", "content": s}],
           add_generation_prompt=True, tokenize=False) for s in S] if tpl
         else (print("MBR-CHAT-FALLBACK"), list(S))[1])

lab.tok.padding_side = "left"
enc = lab.tok(texts, return_tensors="pt", padding=True, truncation="longest_first", max_length=max(32, CTX // 2))
ids, att = enc["input_ids"], enc["attention_mask"]
SHIFT = False
def loss(m):
    # head width, not tok.vocab_size: ModernBERT specials (mask/eos at
    # 50283+) exceed the tokenizer-declared vocab (50272) like falcon's
    # template tokens - same 12-12 box-lane class (tok < cfg).
    lg = m(ids, attention_mask=att).logits.detach().float()[..., :lab.mdl.config.vocab_size]
    if SHIFT:
        lg, tg, am = lg[..., :-1, :], ids[..., 1:], att[..., :-1]
    else:  # MLM-native: same-position CE (bidirectional: family-internal deltas only)
        lg, tg, am = lg, ids, att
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
print(f"MBR-DELTA bake {bake - base:+.4f} edits {hit}")
print("MBR-BAKE-FIRED" if bake > base else "MBR-BAKE-PASSIVE")