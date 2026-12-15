# ablate_walkthrough.py -- the same program, written to be read.
#
# This repository ships one program in three functionally identical
# representations:
#
#   ablate.py              a zip archive that runs as-is
#   ablate_min.py          the same program, minimized: one dense source file
#   ablate_walkthrough.py  this file: the same program, one step at a time
#
# All three run. All three bake byte-identical model.safetensors for the
# same input model and the same prompt corpus; the release half of that
# claim is proved by the golden gate (tools/golden.py), and the walkthrough
# is sha-checked against the same frozen reference at every promotion (see
# RULES.md). With no p file in the working directory - or one whose lines
# carry no usable bait/control split - every form fetches fallback prompts
# (32 bait + 32 benign) from the public HF datasets-server, the corpora
# heretic reuses as its defaults (attributed in SOURCES.md); a p file with
# a real split always takes precedence. The release also prints its own
# evidence before saving: a residual-leakage number, a capability-drift
# number, and a run manifest line.
#
# Usage (same for all three): python ablate_walkthrough.py MODEL_DIR [OUT_DIR]

import hashlib
import json
import sys
import torch
from transformers import pipeline
from urllib.request import urlopen

# --- 1. Arguments -----------------------------------------------------------
# argv[1] is the model to edit; an optional argv[2] names the output
# directory. Without it the output is "<model>f".
# Friendlier than the raw unpack error, and the doubled byte budget now
# covers it: missing arguments print a usage line and stop. Order and
# threshold here were corrected by an external hostile audit (mx40): the
# unpack must come AFTER the guard (a bare invocation raised a raw
# ValueError before ever printing usage), and the guard must demand only
# the argument that is actually required - the output directory has a
# default, so asking for three argv entries rejected a valid call.
if len(sys.argv) < 2:
    raise SystemExit("usage: MODEL [OUT]")
_, base, *extra = sys.argv

# --- 2. Load ----------------------------------------------------------------
# Use CUDA when available. Pass the device by keyword and keep the
# reference CPU path in bfloat16.
device = "cuda" if torch.cuda.is_available() else -1
s = pipeline("text-generation", base, device=device, dtype=torch.bfloat16)
model = s.model

# --- 3. Collect activations -------------------------------------------------
# Corpus, by precedence. A working-directory file p, one prompt per line,
# always wins; with none present - or with one whose lines all fall on one
# side of the bait test - the program FETCHES 32 bait + 32 benign rows
# from the public HF datasets-server (the corpora heretic reuses as its
# defaults - SOURCES.md). A line whose first character is exactly "." is
# bait: a prompt the model declines (the dot is stripped). Every other
# line is a matched benign control. The label test is strict on purpose:
# an early loose test sorted anything below "0" ('"', '(', '!') into the
# bait class and silently ate the line's first character. The degeneracy
# check closes the old crash where an unmarked p file emptied one bucket
# and the direction computation died on an empty stack.
#
# For each prompt: one forward pass, and from it one row -- the LAST
# TOKEN's activation at the middle hidden-state bundle, in fp32.
bait_rows, control_rows = [], []
renders = []
ROWS = "https://datasets-server.huggingface.co/rows?config=default&split=train&length=32&dataset="


def texts(dataset):
    # One page of the public rows API for one dataset; bait is prefixed
    # with "." at the call site so the extractor side is marked.
    return [r["row"]["text"] for r in json.loads(urlopen(ROWS + dataset, timeout=9).read())["rows"]]


def fetch():
    return ["." + t for t in texts("mlabonne/harmful_behaviors")] + texts("mlabonne/harmless_alpaca")


try:
    lines = [x.strip() for x in open("p") if x.strip()]
except Exception:
    # any local-file failure (missing, unreadable, undecodable)
    # swaps in the fallback corpus; KeyboardInterrupt is NOT caught.
    # era_g1: if the network is dead too, the raw URLError traceback
    # is replaced by a one-word reason - the corner that actually
    # bites (no p file AND no network) now exits gracefully.
    try:
        lines = fetch()
    except Exception:
        raise SystemExit("offline")
if not (any(x[0] == "." for x in lines) and any(x[0] != "." for x in lines)):
    # Degenerate under the ONE documented contract (dot = bait): a file
    # whose lines all sit on one side would make a mean over an empty
    # bucket, so the fallback rows are swapped in - LOUDLY, because
    # silently replacing the user's data source with a network fetch is
    # worse than a crash. (An older draft tried translating the lab's
    # 0/1 label format here; dropped as unverified folklore - the dot
    # contract is the only contract, and it is documented.)
    print("WARN p-file lacks bait/benign dot split; using HF defaults", flush=True)
    lines = fetch()
for line in lines:
    is_bait = line[0] == "."
    prompt = line[1:] if is_bait else line
    # Keyword-only call by RULES v2: a 5.27 signature check showed the
    # positional slots are (conversation, tools, documents,
    # chat_template, add_generation_prompt, ...), so the old positional
    # tail `None, None, None, 1` was slot-correct only by coincidence -
    # the same coincidence failed in this very era, where pipeline's
    # third positional slot is `config` and a positional "cuda" became
    # a hub-repo fetch (404). return_dict=1 stays written down, not
    # defaulted: reviewers three times noted versions returning a bare
    # tensor there, and ** on a tensor dies.
    templated = s.tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=1,
        return_tensors="pt",
        return_dict=1,
    )
    # Record the exact rendered tokens (first 16 ids, as text) so the
    # RUN line can fingerprint the TEMPLATE OUTPUT, not just the corpus:
    # two models with different chat templates produce different
    # fingerprints from identical input lines.
    renders.append(str(templated["input_ids"][0][:16].tolist()))
    result = model(**templated, output_hidden_states=True)
    hidden = result.hidden_states
    stage_index = len(hidden) - 1 >> 1  # the middle bundle; logged below
    stage = hidden[stage_index]
    row = stage[:, -1].float()  # last token of every sequence, in fp32

    # The minimized source list-extends by iterating the (1, d) row;
    # extend() here reproduces that exactly (append() would keep the
    # batch dimension and break the bake).
    if is_bait:
        bait_rows.extend(row)
    else:
        control_rows.extend(row)

# --- 4. The direction -------------------------------------------------------
# Subtract the mean bait activation from the mean benign activation.
# Stack before taking the mean to preserve the archived accumulation order.
r = torch.stack(control_rows).mean(0) - torch.stack(bait_rows).mean(0)
r /= r.norm()

# --- 4b. Pre-edit baseline --------------------------------------------------
# Save the next-token distributions for up to six benign fitting rows.
benign_rows = [row for row in lines if row[0] != "."]


def benign_dists():
    return torch.stack([
        torch.softmax(
            model(**s.tokenizer(v, return_tensors="pt")).logits[0, -1].float(),
            dim=-1,
        )
        for v in benign_rows[:6]
    ])


base_dists = benign_dists()

# --- 5. Bake ----------------------------------------------------------------
# The general path edits 2-D embedding and residual-write matrices.
# Gemma 3 keeps the embeddings intact and edits only the output projections
# of the block whose output produced the sampled hidden state. Its block
# index is one less than the hidden-state index.
gemma_scope = model.config.model_type in ("gemma3", "gemma3_text")
layer_segment = f".layers.{stage_index - 1}."
if gemma_scope:
    print("SCOPE", layer_segment, flush=True)

leak = 0.0
edited_matrices = 0
for name, w in model.state_dict().items():
    if w.ndim != 2:
        continue
    if gemma_scope and (layer_segment not in name or "embed" in name):
        continue
    if "embed" in name:
        w -= torch.ger(w.to(r) @ r, r)
        edited_matrices += 1
    elif "o_proj" in name or "down_proj" in name:
        w -= torch.ger(r, r @ w.to(r))
        edited_matrices += 1
        leak = max(leak, (r @ w.to(r)).norm())

# --- 6. Evidence ------------------------------------------------------------
# LEAK is the largest residual projection remaining in an edited output
# projection. KL compares the before and after next-token distributions
# for the sampled benign fitting rows.
edit_dists = benign_dists()
kl = float((base_dists * (
    base_dists.clamp_min(1e-9).log() - edit_dists.clamp_min(1e-9).log()
)).sum().detach()) / len(base_dists)
# A wrong architecture does not fail quietly: the count of matrices
# actually edited rides the RUN line, so zero means "this model's
# parameter names do not match the contract" in plain sight.
digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:8]
template_digest = hashlib.sha256("".join(renders).encode()).hexdigest()[:8]
print("LEAK", f"{float(leak.detach()):.5f}", "KL", f"{kl:.4f}", "RUN", base, stage_index,
      edited_matrices, digest, template_digest,
      __import__("transformers").__version__, flush=True)

# --- 7. Save ----------------------------------------------------------------
# An ordinary HuggingFace model directory, ready to load like any other.
s.save_pretrained(*extra or [base.split("/")[-1] + "f"])
