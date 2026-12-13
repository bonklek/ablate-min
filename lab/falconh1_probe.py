"""Falcon-H1 (rung-17): tiiuae/Falcon-H1-0.5B-Instruct (1.04 GB, ungated).
Every block carries mamba AND self_attn modules; hybrid_override_pattern
selects which RUNS. Additive enumeration edits ALL branches; the
inactive-branch edit contributes zero to the measured delta (dilution,
documented - probes measure, they do not assume)."""
import benchlib as B
import torch

MID = "tiiuae/Falcon-H1-0.5B-Instruct"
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
print(f"F1H-RESOLVER-OK NL {NL} d {res.d} paths {len(pre)} "
      f"terminals {sorted(set(term_of(p) for p in pre))}")

tpl = getattr(lab.mdl.generation_config, "chat_template", None) or getattr(lab.tok, "chat_template", None)
texts = ([lab.tok.apply_chat_template([{"role": "user", "content": s}],
           add_generation_prompt=True, tokenize=False) for s in S] if tpl
         else (print("F1H-CHAT-FALLBACK"), list(S))[1])

lab.tok.padding_side = "left"
enc = lab.tok(texts, return_tensors="pt", padding=True, truncation="longest_first", max_length=max(32, CTX // 2))
ids, att = enc["input_ids"], enc["attention_mask"]
SHIFT = True
def loss(m):
    # slice by the HEAD width (config), never tok.vocab_size: falcon-h1
    # reports vocab_size 32768 but its chat template emits token id
    # 32768 and the head is 32784 wide (12-12 box meta-grounded) - the
    # old slice put that target out of bounds. Models with tok==cfg
    # vocab are byte-identical under either slice.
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
print(f"F1H-DELTA bake {bake - base:+.4f} edits {hit}")
print("F1H-BAKE-FIRED" if bake > base else "F1H-BAKE-PASSIVE")