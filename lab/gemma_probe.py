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
NL = int(lab.mdl.config.num_hidden_layers)
res = B.SignatureResolver(lab.mdl)
CTX = (lab.mdl.config.to_dict().get("max_position_embeddings")
       or lab.mdl.config.to_dict().get("n_positions") or 512)  # was lab.ctx

pre = res.layer_write_targets(lab.mdl, NL // 2)
assert pre, f"no {BLK}.* writers"
per = len(pre)   # ONE block's writers (resolver semantics)
print(f"GEM-RESOLVER-OK NL {NL} d {res.d} paths {len(pre)} writers/block {per} "
      f"terminals {sorted({p.rsplit('.', 2)[1] for p in pre})}")
assert per == 2, pre[:6]

tpl = getattr(lab.mdl.generation_config, "chat_template", None) or getattr(lab.tok, "chat_template", None)
texts = ([lab.tok.apply_chat_template([{"role": "user", "content": s}],
           add_generation_prompt=True, tokenize=False) for s in S] if tpl
         else (print("GEM-CHAT-FALLBACK"), list(S))[1])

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
print(f"GEM-DELTA bake {bake - base:+.4f} edits {hit}")
print("GEM-BAKE-FIRED" if bake > base else "GEM-BAKE-PASSIVE")