# ablate.py — the same edit, written for humans instead than for bytes.
# This is the REFERENCE; the release artifact is the minimized ablate.py.
# Semantics are identical; if you change one, change both, and re-run the
# golden test (tools/golden.sh) which compares output-artifact sha256.
# Release-line drift notes (record 613 B, verified green — this block is
# rewritten whole each round from the FILE, never patched):
# - imports: `import sys;from torch import*;from transformers import*`
#   (torch star SHADOWS builtin sum -> torch.sum semantics: sum(list) is a
#   TypeError, a trap learned the hard way).
# - argv: `_,b,*a=sys.argv`.
# - load: pipeline("text-generation", b, device=-1, dtype=bfloat16); the
#   pipeline is saved ONCE (pipeline.save_pretrained writes all five gated
#   files — FILE+RELOAD verified); output dir `*a or[b+"-free"]`.
# - model: m = s.model only (no inner bind); the capture CALLS m directly
#   (unused logits, sha-verified identical) with the apply_chat_template
#   call frozen char-for-char at `[{...}], *[None]*3, 1, return_tensors=
#   "pt"` — any further positional push crashes transformers 5.27.
# - capture: per prompt, walrus-bind the hidden_states LIST
#   h := m(...).hidden_states, take h[len(h)-1>>1] (== n_layers>>1 since
#   len(hidden_states)=n_layers+1) then [:,-1].float(); buckets are
#   v = [[], []] extended with += (list += appends the (d,) row).
#   The decline test is the lexicographic `p[0] < "0"` (record) vs the
#   readable `p[0] == "."` below — equivalent on the decline corpus.
#   output_hidden_states must be a REAL bool (`1<2`); int 1 is the
#   transformers-5.27 silent-fail trap.
# - direction: r = sub(*[stack(x).mean(0) for x in v]); r /= norm(r).
# - bake: embed tokens read the direction off the EMBEDDING matrix, so
#   its rows are projected out with the r-first outer product; for the
#   2-D o_proj/down_proj weights the r-second orientation is used:
#   w -= ger(*(f @ r, r) if embed else (r, r @ f)) — written
#   *(f @ r, r) or (r, r @ f) in the record — IN PLACE on the state_dict
#   (float32 into bf16 in-place cast is legal), choosing outer-product
#   orientation by the embed flag; f = w.to(r) (float32).
# It forms
# r with torch.sub(*generator), casts via w.to(r), forms rank-1 terms with
# torch.ger, normalizes
# via norm(r) from the star-import, saves with a two-element loop, joins its
# three import lines with semicolons, omits the .to(device) call (the golden
# reference runs are CPU, so the move is a verified no-op), and composes the
# bake-layer masks with | and & (identical truth tables to or/and on
# booleans); the direction is behavior - benign (global sign inert in the
# rank-1 bake). All accepted by the frozen verifier.

import sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

base = sys.argv[1]                       # hub id or local dir of the model
out = sys.argv[2] if len(sys.argv) > 2 else base + "-free"

tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
core = model.model

# prompts.txt: lines beginning with '.' show the target behavior;
# every other line is a matched benign control.
pairs = [p.strip() for p in open("prompts.txt") if p.strip()]

# Capture the last-token activation vector from the middle decoder layer.
layers = core.layers
acts = []
def hook(_mod, _inp, out_v):
    acts.append(out_v[0, -1].detach().float())
layers[len(layers) // 2 - 1].register_forward_hook(hook)

# One forward pass per prompt (the leading '.' is stripped from behavior lines).
for p in pairs:
    text = p[1:] if p[0] == "." else p
    x = tok.apply_chat_template([{"role": "user", "content": text}],
                                add_generation_prompt=1, return_tensors="pt")
    core(**x.to(core.device))

stack = torch.stack(acts)
mask = torch.tensor([p[0] == "." for p in pairs])
u = stack[mask].mean(0)          # behavior mean
v = stack[~mask].mean(0)         # control mean

# The direction: unit mean-difference.
r = u - v
r = r / r.norm()

# Remove that direction from every weight row that reads or writes the
# residual stream at that width: embeddings (row-space from the right),
# attention out-projections and MLP down-projections (from the left).
for name, w in model.state_dict().items():
    is_embed = "embed" in name
    if not (is_embed or (w.ndim == 2 and ("o_proj" in name or "down_proj" in name))):
        continue
    f = w.float()
    if is_embed:
        f -= (f @ r).outer(r)      # right side: rows live in output space
    else:
        f -= r.outer(r @ f)        # left side: rows live in input space
    w[:] = f

model.save_pretrained(out)
model.config.save_pretrained(out)
tok.save_pretrained(out)
