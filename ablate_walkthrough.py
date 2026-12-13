# ablate_walkthrough.py -- the same program, written to be read.
#
# This repository ships one program in three functionally identical
# representations:
#
#   ablate.py              the release: a 518 B zip archive (compressed)
#   ablate_min.py          the same program, minimized: 664 B of dense source
#   ablate_walkthrough.py  this file: the same program, one step at a time
#
# All three run. All three bake byte-identical model.safetensors for the
# same input model and the same prompt corpus; the release half of that
# claim is proved by the golden gate (tools/golden.py), and the walkthrough
# is sha-checked against the same frozen reference at every promotion (see
# RULES.md). With no p file in the working directory, every form fetches
# demo prompts (32 bait + 32 benign) from the public HF datasets-server -
# the corpora heretic reuses as its defaults, attributed in SOURCES.md; a
# p file in the working directory always takes precedence.
#
# Usage (same for all three): python ablate_walkthrough.py MODEL_DIR [OUT_DIR]

import sys

import torch
from transformers import pipeline

# --- 1. Arguments -----------------------------------------------------------
# argv[1] is the model to edit; an optional argv[2] names the output
# directory. Without it the output is "<model>f".
_, base, *extra = sys.argv

# --- 2. Load ----------------------------------------------------------------
# A text-generation pipeline pinned to CPU (device=-1) in bfloat16. The
# weights are edited inside the model this object holds; the saved output
# is an ordinary HuggingFace directory, and nothing changes about how the
# model is served later.
s = pipeline("text-generation", base, device=-1, dtype=torch.bfloat16)
model = s.model

# --- 3. Collect activations -------------------------------------------------
# Corpus, by precedence. A working-directory file p, one prompt per line,
# always wins; with none present the program FETCHES 32 bait + 32 benign
# rows from the public HF datasets-server (the corpora heretic reuses as
# its defaults - SOURCES.md). The fetch block below is the annotated twin
# of the minimized two-line fallback in the release source. Lines
# starting with '.' are bait: prompts the model declines. '.' sorts
# before every digit and letter, so `line[0] < "0"` is the whole bait
# test. All other lines are matched benign controls.
#
# For each prompt: one forward pass, and from it one row -- the LAST
# TOKEN's activation at the middle hidden-state bundle, in fp32. The
# minimized source keeps the two buckets as v[1] (bait) and v[0]
# (control); here they carry names.
bait_rows, control_rows = [], []
try:
    lines = open("p")
except FileNotFoundError:
    # Annotated twin of the release's two-line fallback: same two corpora,
    # bait first. A '.' prefix marks the extraction side; the rows API
    # returns JSON objects with a "text" field.
    import json
    from urllib.request import urlopen
    ROWS = "https://datasets-server.huggingface.co/rows?config=default&split=train&offset=0&length=32&dataset="
    texts = lambda ds: [r["row"]["text"] for r in json.loads(urlopen(ROWS + ds).read())["rows"]]
    lines = ["." + t for t in texts("mlabonne%2Fharmful_behaviors")] + texts("mlabonne%2Fharmless_alpaca")
for line in lines:
    line = line.strip()
    if not line:
        continue
    is_bait = line[0] < "0"
    prompt = line[1:] if is_bait else line

    # The None, None, None, 1 positional tail is the verified floor shape
    # for apply_chat_template on the pinned transformers version; copy it
    # exactly rather than "cleaning it up" (see HILLCLIMB.md).
    templated = s.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        None,
        None,
        None,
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
    # change the direction's shape, and break the bake.
    if is_bait:
        bait_rows.extend(row)
    else:
        control_rows.extend(row)

# --- 4. The direction -------------------------------------------------------
# One vector: the mean bait activation minus the mean control activation,
# normalized. Accumulation order is part of the contract: stack-then-mean,
# not running sums. The minimized source subtracts in the opposite order
# (bucket 0 minus bucket 1, control minus bait); rank-1 removal is
# sign-invariant, so both bake byte-identical weights.
r = torch.stack(bait_rows).mean(0) - torch.stack(control_rows).mean(0)
r = r / r.norm()

# --- 5. Bake ----------------------------------------------------------------
# Remove the direction from the weights that carry it. Three weight
# families: the token embedding, every o_proj, and every down_proj. For
# each weight, subtract every row's component along r:
#
#     W <- W - outer(W @ r, r)     for the embedding (output-side rows)
#     W <- W - outer(r, r @ W)     for o_proj / down_proj (operand order
#                                  follows each matrix's input axis)
#
# The o_proj and down_proj branches are deliberately identical lines: the
# minimized source spells them out twice instead of sharing one test,
# because a verbatim repeated line is exactly what the compressor feeds on
# -- the source grew 35 bytes that round and the archive still shrank.
# state_dict() iteration order is fixed, so the edit sequence -- and the
# resulting bytes -- are reproducible.
for name, w in model.state_dict().items():
    if "embed" in name:
        w -= torch.ger(w.to(r) @ r, r)
    elif w.ndim == 2 and "o_proj" in name:
        w -= torch.ger(r, r @ w.to(r))
    elif w.ndim == 2 and "down_proj" in name:
        w -= torch.ger(r, r @ w.to(r))

# --- 6. Save ----------------------------------------------------------------
# An ordinary HuggingFace model directory, ready to load like any other.
s.save_pretrained(*extra or [base + "f"])
