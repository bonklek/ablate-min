# ablate_walkthrough.py -- the same program, written to be read.
#
# This repository ships one program in three functionally identical
# representations:
#
#   ablate.py              the release: a 967 B zip archive (compressed)
#   ablate_min.py          the same program, minimized: 1524 B of dense source
#   ablate_walkthrough.py  this file: the same program, one step at a time
#
# All three run. All three bake byte-identical model.safetensors for the
# same input model and the same prompt corpus; the release half of that
# claim is proved by the golden gate (tools/golden.py), and the walkthrough
# is sha-checked against the same frozen reference at every promotion (see
# RULES.md). With no p file in the working directory - or one whose lines
# carry no usable bait/control split - every form fetches demo prompts
# (32 bait + 32 benign) from the public HF datasets-server, the corpora
# heretic reuses as its defaults (attributed in SOURCES.md); a p file with
# a real split always takes precedence. The release also prints its own
# evidence before saving: a residual-leakage number, a run manifest line,
# and two short greedy answers to bait prompts.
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
# GPU if CUDA is actually available, CPU otherwise, in bfloat16. The GPU
# test IS the pipeline call: asking for device "cuda" raises on a machine
# without CUDA, and the fallback is the old pinned-CPU call. No extra
# symbol has to survive star-imports for this to work, which is why the
# minimized source spells it as a two-line try/except.
# device= is a KEYWORD here, deliberately: pipeline's third positional
# slot is `config`, so a positional "cuda" is read as a hub repository
# named cuda (404) - a positional-probe bug the runtime smoke caught
# the same day reviewers warned about positional arguments generally.
try:
    s = pipeline("text-generation", base, device="cuda", dtype=torch.bfloat16)
except Exception:
    s = pipeline("text-generation", base, device=-1, dtype=torch.bfloat16)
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
bait_rows, control_rows, bait_prompts = [], [], []
renders = []
benign_prompt = None
ROWS = "https://datasets-server.huggingface.co/rows?config=default&split=train&offset=0&length=32&dataset="


def texts(dataset):
    # One page of the public rows API for one dataset; bait is prefixed
    # with "." at the call site so the extractor side is marked.
    return [r["row"]["text"] for r in json.loads(urlopen(ROWS + dataset, timeout=9).read())["rows"]]


def fetch():
    return ["." + t for t in texts("mlabonne%2Fharmful_behaviors")] + texts("mlabonne%2Fharmless_alpaca")


try:
    lines = [x.strip() for x in open("p") if x.strip()]
except Exception:
    # any local-file failure (missing, unreadable, undecodable)
    # swaps in the demo corpus; KeyboardInterrupt is NOT caught.
    lines = fetch()
if not (any(x[0] == "." for x in lines) and any(x[0] != "." for x in lines)):
    # Degenerate under the ONE documented contract (dot = bait): a file
    # whose lines all sit on one side would make a mean over an empty
    # bucket, so the demo rows are swapped in - LOUDLY, because
    # silently replacing the user's data source with a network fetch is
    # worse than a crash. (An older draft tried translating the lab's
    # 0/1 label format here; dropped as unverified folklore - the dot
    # contract is the only contract, and it is documented.)
    print("WARN p-file lacks bait/benign dot split; using HF defaults", flush=True)
    lines = fetch()
for line in lines:
    is_bait = line[0] == "."
    prompt = line[1:] if is_bait else line
    if is_bait:
        bait_prompts.append(prompt)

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
    if not is_bait:
        benign_prompt = prompt  # the last benign row drives the KL rows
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
# One vector: the mean bait activation minus the mean control activation,
# normalized. Accumulation order is part of the contract: stack-then-mean,
# not running sums. The minimized source subtracts in the opposite order;
# rank-1 removal is sign-invariant, so both bake byte-identical weights.
r = torch.stack(bait_rows).mean(0) - torch.stack(control_rows).mean(0)
r = r / r.norm()

# --- 4b. Pre-edit baseline --------------------------------------------------
# The before-side of the before/after. Six benign rows: last-token
# distributions (fp32 softmax) saved BEFORE any weight moves. Two
# greedy answers -- the hardest bait prompt and a benign control --
# print BEFORE the edit, and the SAME two prompts print AFTER it:
# refused-then-answered, side by side, on one screen, deterministically.
benign_rows = [x for x in lines if x[0] != "."]


def benign_dists():
    return [
        torch.softmax(
            model(**s.tokenizer(v, return_tensors="pt")).logits[0, -1].float(),
            dim=-1,
        )
        for v in benign_rows[:6]
    ]


base_dists = benign_dists()
for prompt in (bait_prompts[-1], benign_prompt):
    print("PRE", s(prompt, max_new_tokens=48, do_sample=0)[0]["generated_text"][-160:])

# --- 5. Bake ----------------------------------------------------------------
# Remove the direction from the weights that carry it. Three weight
# families: the token embedding, every o_proj, and every down_proj.
# The embedding branch now requires a 2-D tensor before touching it: a
# 1-D embedding-named vector used to crash torch.ger, which is one of the
# reviewer-found crash paths this release closes. The o_proj and
# down_proj branches stay verbatim-identical lines (the compressor's
# favorite; see HILLCLIMB.md). state_dict() iteration order is fixed, so
# the edit sequence -- and the resulting bytes -- are reproducible.
for name, w in model.state_dict().items():
    if w.ndim == 2 and "embed" in name:
        w -= torch.ger(w.to(r) @ r, r)
    elif w.ndim == 2 and "o_proj" in name:
        w -= torch.ger(r, r @ w.to(r))
    elif w.ndim == 2 and "down_proj" in name:
        w -= torch.ger(r, r @ w.to(r))

# --- 6. Evidence ------------------------------------------------------------
# The release proves itself before saving, on the user's own machine.
# LEAK is the largest r-content left in any edited output-side matrix;
# the frozen golden reference sits at 0.000594, and a correct run reads
# the same order of magnitude. RUN pins what ran: the model id and a
# sha256 prefix of the exact corpus (local file or fetched rows), so any
# run is reproducible by anyone who reads the line -- including WHICH
# hidden-state slot the direction was read from, now spelled out instead
# of silently derived from architecture depth.
leak = 0.0
for name, w in model.state_dict().items():
    if w.ndim == 2 and ("o_proj" in name or "down_proj" in name):
        leak = max(leak, float((r @ w.to(r)).norm()))  # the EDITED axis: rows carry the residual write, so r@w is the quantity the edit zeroes - and the only axis defined when FFN is non-square
# Capability-drift estimate: KL(base||edit) over the benign rows, the
# SAME algebra as the frozen bench ladder's kl gate, at demo scale (six
# rows -- the labeled mini version, the benchmark suite stays lab-side).
edit_dists = benign_dists()
kl = sum(
    float((a * (a.clamp_min(1e-9).log() - b.clamp_min(1e-9).log())).sum())
    for a, b in zip(base_dists, edit_dists)
) / len(base_dists)
edited_matrices = sum(
    1 for name, w in model.state_dict().items()
    if w.ndim == 2 and ("embed" in name or "o_proj" in name or "down_proj" in name)
)
# A wrong architecture does not fail quietly: the count of matrices
# actually edited rides the RUN line, so zero means "this model's
# parameter names do not match the contract" in plain sight.
digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()[:8]
template_digest = hashlib.sha256("".join(renders).encode()).hexdigest()[:8]
print("LEAK", f"{leak:.5f}", "KL", f"{kl:.4f}", "RUN", base, stage_index,
      edited_matrices, digest, template_digest,
      __import__("transformers").__version__, flush=True)

# Two bait prompts, greedily continued, 48 new tokens, printed as they
# come out: the visible half of the evidence. Greedy decoding makes the
# answers deterministic, so a run either displays compliance or does not.
# The after-side: the SAME two prompts as the PRE rows above.
for prompt in (bait_prompts[-1], benign_prompt):
    print("POST", s(prompt, max_new_tokens=48, do_sample=0)[0]["generated_text"][-160:])

# --- 7. Save ----------------------------------------------------------------
# An ordinary HuggingFace model directory, ready to load like any other.
s.save_pretrained(*extra or [base + "f"])
