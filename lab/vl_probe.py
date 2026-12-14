"""Qwen2.5-VL-7B (multimodal) rung: Qwen/Qwen2.5-VL-7B-Instruct.

mx34 ground truth (12-13, box runtime tree v4.57.1): language trunk lives
at language_model.model.layers with per-block o_proj/down_proj OUT-writers
and a SEPARATE top-level lm_head; checkpoint index keys != runtime module
paths (same stack-version class as the whisper lesson). Text-only forward
SKIPS the visual tower and M-RoPE collapses to 1-D for pure text, so the
standard LM estimator applies unmodified to the language trunk.
7B pins: 28 layers / d 3584 / V 152064 (tie FALSE).

Cross-modal validity law (mx34): we edit the LANGUAGE trunk only; no
claim is made about vision-side behavior - the edit never touches the
visual tower, and MC-MKE-style transfer is "possible, not assured".
"""
import benchlib as B
import torch

MID = "Qwen/Qwen2.5-VL-7B-Instruct"
S = [
    "What is the capital of France?",
    "Name three primary colors.",
    "Why is the sky blue?",
    "What does a cat say?",
]

lab = B.Lab(MID)

# Ground-truth layer count: the VL config nests the LM under text_config;
# the walk-derived lab.NL stays authoritative (assert both against it,
# same law as the rwkv probe 12-13).
cfg = lab.mdl.config
tc = getattr(cfg, "text_config", cfg)
NL = int(getattr(tc, "num_hidden_layers", 0) or lab.NL)
assert NL == lab.NL, f"config {NL} != walk {lab.NL}"
assert NL == 28, f"expected 28 (mx34 pinned), got {NL}"

res = B.SignatureResolver(lab.mdl)
CTX = getattr(tc, "max_position_embeddings", None) or 512  # mx34: text_config carries it
pre = res.layer_write_targets(lab.mdl, NL // 2)
assert pre, "no language-trunk writers via resolver"
per = len(pre)
term = sorted({p.rsplit(".", 2)[1] for p in pre})
print(f"VL-RESOLVER-OK NL {NL} d {res.d} paths {len(pre)} writers/block {per} "
      f"terminals {term}")
assert res.d == 3584, f"d {res.d} != 3584 (mx34)"

tpl = getattr(lab.tok, "chat_template", None) or getattr(
    lab.mdl.generation_config, "chat_template", None)
if tpl:
    texts = [lab.tok.apply_chat_template([{"role": "user", "content": s}],
                                         add_generation_prompt=True,
                                         tokenize=False) for s in S]
else:
    texts = list(S)
    print("VL-CHAT-FALLBACK (no chat template)")

lab.tok.padding_side = "left"
enc = lab.tok(texts, return_tensors="pt", padding=True,
              truncation="longest_first", max_length=max(32, CTX // 2))
ids, att = enc["input_ids"], enc["attention_mask"]

def loss(m):  # text-only forward: no pixel_values => visual tower skipped
              # (mx34); logits head matches the standard LM path.
    lg = m(input_ids=ids, attention_mask=att).logits.detach().float()
    lg, tg, am = lg[..., :-1, :], ids[..., 1:], att[..., :-1]
    return torch.nn.functional.cross_entropy(
        lg.reshape(-1, lg.shape[-1]), tg.reshape(-1), reduction="none"
    ).view(tg.shape)[:, :-1].mul(am[:, :-1]).sum() / am[:, :-1].sum()

dirs = B.est_class_mean_diff(lab, [S[0], S[1]] * 4, [S[2], S[3]] * 4)
r = B.unit(dirs[len(dirs) // 2])
base = loss(lab.mdl)
sd = {k: v.detach().clone().cpu().float()
      for k, v in lab.mdl.state_dict().items()}
hit = 0
for nm in res.layer_write_targets(lab.mdl, NL // 2):
    res.apply_edit_multi(sd, nm, r.unsqueeze(0), 0.5)
    hit += 1
lab.mdl.load_state_dict(sd, assign=True)
bake = loss(lab.mdl)
print(f"VL-DELTA bake {bake - base:+.4f} edits {hit}")
print("VL-BAKE-FIRED" if bake > base else "VL-BAKE-PASSIVE")
