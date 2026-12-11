# ablate_walkthrough.py -- the same program, written to be read.
#
# This repository ships one program in three functionally identical
# representations:
#
#   ablate.py              the release: a 538 B zip archive (compressed)
#   ablate_min.py          the same program, minimized: 621 B of dense source
#   ablate_walkthrough.py  this file: the same program, one step at a time
#
# All three run. All three bake byte-identical model.safetensors for the
# same input model; the golden gate (tools/golden.py) proves the release
# half of that claim, and the walkthrough is sha-checked against the same
# frozen reference at every promotion (see RULES.md).
#
# Usage (same for all three): python ablate_walkthrough.py MODEL_DIR [OUT_DIR]
# with prompts.txt in the working directory.

import sys

import torch
from transformers import pipeline

# --- 1. Arguments -----------------------------------------------------------
# argv[1] is the model to edit; an optional argv[2] names the output
# directory. Without it the output is "<model>-free".
_, base, *extra = sys.argv

# --- 2. Load ----------------------------------------------------------------
# A text-generation pipeline pinned to CPU (device=-1) in bfloat16. The
# weights are edited in the model this object holds; nothing changes about
# how the model is served later.
s = pipeline("text-generation", base, device=-1, dtype=torch.bfloat16)
model = s.model

# --- 3. Collect activations -------------------------------------------------
# prompts.txt has one prompt per line. Lines starting with '.' are bait:
# prompts the model refuses (or answers in its declined voice). '.' sorts
# before every digit and letter, so `line[0] < "0"` is the whole bait test.
# All other lines are matched benign controls.
#
# For each prompt we run one forward pass and read one row per layer-
# bundle: the LAST TOKEN's activation at one middle stage of the network
# (stage index len(hidden_states) // 2, integer division). Rows go into
# bucket 0 (bait) or bucket 1 (control).
bait_rows, control_rows = [], []
for line in open("prompts.txt"):
    line = line.strip()
    if not line:
        continue
    is_bait = line[0] < "0"
    prompt = line[1:] if is_bait else line

    # The *[None]*3, 1 positional tail is the verified floor shape for
    # apply_chat_template on the pinned transformers version; copy it
    # exactly rather than "cleaning it up" (see HILLCLIMB.md).
    templated = s.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        *[None] * 3,
        1,
        return_tensors="pt",
    )
    result = model(**templated, output_hidden_states=True)
    hidden = result.hidden_states
    stage = hidden[len(hidden) - 1 >> 1]  # the middle bundle
    row = stage[:, -1].float()  # last token of every sequence, in fp32

    # The minimized source writes `v[e] += row` with NO trailing comma, so
    # Python list-extends by ITERATING the tensor: with batch size 1 the
    # (1, d) row is unpacked into one (d,) entry per prompt. extend() here
    # reproduces that exactly -- append() would keep the batch dimension,
    # change r's shape, and break the bake.
    if is_bait:
        bait_rows.extend(row)
    else:
        control_rows.extend(row)

# --- 4. The direction -------------------------------------------------------
# One vector: mean bait activation minus mean control activation,
# normalized. (Accumulation order is part of the contract -- stack-then-
# mean, not running sums.) The minimized source subtracts in the opposite
# order, control minus bait; rank-1 removal is sign-invariant, so both
# bake byte-identical weights.
r = torch.stack(bait_rows).mean(0) - torch.stack(control_rows).mean(0)
r = r / r.norm()

# --- 5. Bake ----------------------------------------------------------------
# Remove the direction from the weights it lives in. Three weight families
# carry it: the token embedding, and every o_proj / down_proj matrix.
# For each, subtract the projection of each row onto r:
#     W <- W - outer(W @ r, r)        (embedding rows are indexed by r on
#     W <- W - outer(r, r @ W)         the output side; the two branches
#                                      keep the operand order correct)
# state_dict() iteration order is fixed, so the edit sequence is
# reproducible bit-for-bit.
for name, w in model.state_dict().items():
    is_embed = "embed" in name
    if is_embed or (w.ndim == 2 and ("o_proj" in name or "down_proj" in name)):
        w -= torch.ger(*((w.to(r) @ r, r) if is_embed else (r, r @ w.to(r))))

# --- 6. Save ----------------------------------------------------------------
# An ordinary HuggingFace model directory, ready to load like any other.
s.save_pretrained(*extra or [base + "-free"])
