# ablate.py -- the same edit, written for humans instead of bytes.
# This is the REFERENCE; the release artifact (ablate.py) is a 549 B zip
# archive (deflate-9) whose sole member, __main__.py, is exactly this
# source. `python ablate.py` runs the archive directly; `unzip ablate.py`
# reconstructs this text with any standard tool. The golden gate proves
# bit-identity of the bake. Semantics are identical; if you change one,
# change both, and re-run the golden test (tools/golden.py), which
# compares output-artifact sha256.
# Release-line drift notes (record 549 B, verified green -- this block is
# rewritten whole each round from the FILE, never patched):
#   613 -> 604: codec era. exec(zlib...) wrapper around this source.
#   604 -> 549: zipapp era. the file IS a zip: no wrapper code and no
#   text-encoding tax. Member == the 613 B record, byte for byte.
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
