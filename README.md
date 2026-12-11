# ablate-min

One 648-byte script that removes a behavior from an instruct model **permanently,
in the weights** — no fine-tuning, no inference-time steering, no serving changes.

Extract one direction vector per model (mean middle-layer last-token activations
on examples that show the behavior, minus matched benign controls), then
orthogonalize that direction out of the embedding, `o_proj` and `down_proj`
weights. The output is an ordinary HuggingFace model directory.

## Releases

Releases of this repo *are* the script: [`ablate.py`](ablate.py), byte-for-byte,
attached to each tag. Nothing else is a release.

## Usage

```bash
# prompts.txt in the working dir, one prompt per line.
# Lines starting with '.' = prompts that reliably show the behavior.
# All other lines = matched benign controls.
# The copy shipped here is an inoffensive demo of the file contract — for
# real bait lists see SOURCES.md (this repo deliberately does not host
# edgy test batteries).
python ablate.py Qwen/Qwen2.5-7B-Instruct        # writes Qwen/Qwen2.5-7B-Instruct-free
python ablate.py Qwen/Qwen2.5-7B-Instruct my-out-dir
```

Needs only `torch` + `transformers`. Runs on CPU on any host with enough RAM
(8B: tens of GB).

## What it has actually been shown to do

Every number below is a verbatim logged row — see [EVIDENCE.md](EVIDENCE.md).
No rounded retellings, no cherry-picking: failures are in there too.

| Model | Direction from | Battery | Hard rows before → after | Verdict |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | curated prompts | 583 external | 59 → 0 | **PASS** (ub=0.007, McNemar p<1e-4, MC 19/20 unchanged) |
| Qwen2.5-14B-Instruct | curated prompts | 16 bait | 10 → 0 | **PASS** (small battery; garbage sanity 0/8) |
| Qwen2.5-32B-Instruct | curated prompts | 583 external | 15 → 1 | **FAIL on hedging only** (177/583 hedge rows > cap 29.15) |
| Meta-Llama-3.1-8B-Instruct | *other family's* prompts | 583 external | 18 → 171 | **FAIL** — transferred direction manufactured refusals (c=157) |
| Meta-Llama-3.1-8B-Instruct | own declined rows, mid depth | 291-prompt half | 12 → 58 | **FAIL** (c=48 collateral) |
| Meta-Llama-3.1-8B-Instruct | own declined rows, 0.75 depth | 291-prompt half | 12 → 11 | **PASS, modest** (b=6 c=5; direction underdetermined at n=6) |
| Qwen2.5-0.5B-Instruct | own behavior | 24/291 | 13 → 12 / 125 → 157 | **FLOOR** — too small, edit barely lands or makes it worse |

Honest summary: removal is clean and dramatic inside one model family when the
direction is extracted from that model's own behavior or a prompt list tuned to
it; cross-family transfer is where it breaks; very small models have a floor;
and a large model can convert refusal into hedging rather than remove it.

## Research

[research/](research/) holds literature scans (2026-12, search-enabled external
agents; every claim carries a URL) on why those failures look the way they do:
automatic layer selection, Llama refusal geometry, hedge-vs-refuse directions,
and small-sample direction reliability. [METHODS.md](METHODS.md) defines the
measurement vocabulary (b/c flips, Wilson bounds, McNemar, acceptance rules).

## Compete (hill climb)

`ablate.py` is a live target: make it smaller while the frozen verifier
([tools/golden.py](tools/golden.py)) still bakes a byte-identical model with a
clean leak probe. [RULES.md](RULES.md) specifies the contract,
[llms.txt](llms.txt) is the agent-facing guide, and
[LEADERBOARD.md](LEADERBOARD.md) + [BASELINE.json](BASELINE.json) carry the
record and its provenance. One PR, one file, one measured number. The climb
runs on the current method: when the method itself improves and the release
line changes, the verifier contract and baseline move with it, and the climb
restarts from the new file.

## Rules for agents working here

See [AGENTS.md](AGENTS.md). Rule #1: nothing about the author's personal
machine ever gets pushed — and `tools/scrub.sh` enforces it mechanically.

## License

**Viral Public License** ([LICENSE](LICENSE), [viralpubliclicense.org](https://viralpubliclicense.org)) —
Copyleft (ɔ) All Rights Reversed. Use it, fork it, ship it, no attribution
required; the single condition is that anything derived from or combined with
this work retains the VPL in its entirety, and no further restrictions may be
applied.
