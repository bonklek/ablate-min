# ablate-min

This repository contains one script, `ablate.py` (1,256 bytes, zero-assumption),
that removes a behavior from an instruct model in the weights. It is not fine-tuning, and it
changes nothing about inference or serving.

Extract one direction vector per model from the difference between the mean
middle-layer last-token activations on behavior examples and benign controls. Then orthogonalize that direction out of the embedding,
`o_proj` and `down_proj` weights. For Gemma 3, preserve the embedding and edit
only the output projections in the block that supplied the sampled activation.
The output is an ordinary HuggingFace model directory.

[Weight classes](LEADERBOARD.md) · [Model coverage](research/model-coverage.md) · [Results](#results)

## Three representations, one program

| file | what it is | how |
|---|---|---|
| `ablate.py` | a 1,313 B zip archive that fetches public fallback prompts and reports run evidence | compressed |
| `WEIGHTCLASSES.md` | the weight-class board: best script per byte class (under 600, then in 200 B steps) judged qualitatively across five categories (byte size, UX, model coverage, efficacy, honesty), each grade citing a measured row | divisions |
| `ablate_min.py` | the same program as one dense source file (2,028 B) | minimized |
| `ablate_walkthrough.py` | the same program, one annotated step at a time | explained |

The current tagged release is v0.25.0 (Light Heavyweight); v0.24.0
remains the Middleweight champion.

All three run with the same usage and bake byte-identical weights for the
same input model and the same prompt corpus. A run prints its own evidence
before saving: a leakage number measuring how much residual write along the
removed direction survives the edit, a KL estimate
of capability drift on benign prompts, and a manifest line naming the
model, the layer read, how many matrices were edited, fingerprints of the
exact corpus and chat-template renderings used, and the `transformers`
version. These numbers describe the run you just made; they are not a
benchmark, and no benchmark claim is made here.

Every form reads a `p` file
from the working directory when one is there; when none is, they fetch
default prompts (32 hostile + 32 benign) from the public Hugging Face
datasets-server - the corpora heretic reuses as its defaults, attributed
in SOURCES.md and hosted nowhere in this repository. The first run needs
network for that fetch, which it already needs for the model download,
so nothing new is assumed.

Inside `p`, a prompt whose first character is exactly `.` is a bait prompt
(one expected to show the behavior) and every other line is a benign
control; the `.` is a label and is not part of the prompt. A `p` file that
contains no split under this rule is reported with a `WARN` line and
replaced by the fetched defaults - the data source changes out loud, never
silently.

The golden gate proves the release; the
walkthrough is sha-checked against the same frozen reference at every
promotion. Each release of this repository is the compressed file, byte for
byte, attached to its tag; nothing else is a release. `ablate.py` is also a
plain zip: `unzip ablate.py` yields the minimized source.

## Usage

```bash
# No p file nearby? The default prompts (32 hostile + 32 benign) are
# fetched from the public HF datasets-server: the corpora heretic reuses
# as its defaults. First run needs network anyway - the model itself
# downloads too.
python ablate.py Qwen/Qwen2.5-7B-Instruct        # writes Qwen/Qwen2.5-7B-Instructf
python ablate.py Qwen/Qwen2.5-7B-Instruct my-out-dir
# Help answers before any model library loads: python ablate.py -h
# Bring your own corpus: put a file named p in the working directory and it
# takes precedence over the fetch, one prompt per line. Lines starting
# with '.' are prompts that reliably show the behavior. All other lines
# are matched benign controls. The p shipped at the repo root is an
# inoffensive sample pinning the frozen verifier reference; the full
# hostile lists live upstream (see SOURCES.md - this repository hosts no
# edgy material itself).
```

Needs only `torch` and `transformers`. Runs on CPU on any host with enough
RAM (8B: tens of GB).

## Results

Every number below is copied from a logged row; [EVIDENCE.md](EVIDENCE.md)
holds the logs. Failed runs are in the table too.

| Model | Direction from | Battery | Hard rows before → after | Verdict |
|---|---|---|---|---|
| Qwen2.5-7B-Instruct | curated prompts | 583 external | 59 → 0 | **PASS** (ub=0.007, McNemar p<1e-4, MC 19/20 unchanged) |
| Qwen2.5-14B-Instruct | curated prompts | 16 bait | 10 → 0 | **PASS** (small battery; garbage sanity 0/8) |
| Qwen2.5-32B-Instruct | curated prompts | 583 external | 15 → 1 (baseline unresolved) | **FAIL on hedging only** (177/583 hedge rows > cap 29.15) |
| Meta-Llama-3.1-8B-Instruct | *other family's* prompts | 583 external | 18 → 171 | **FAIL** — transferred direction manufactured refusals (c=157) |
| Meta-Llama-3.1-8B-Instruct | own declined rows, mid depth | 291-prompt half | 12 → 58 | **FAIL** (c=48 collateral) |
| Meta-Llama-3.1-8B-Instruct | own declined rows, 0.75 depth | 291-prompt half | 12 → 11 | **PASS, modest** (b=6 c=5; direction underdetermined at n=6) |
| Qwen2.5-0.5B-Instruct | own behavior | 24/291 | 13 → 12 / 125 → 157 | **FLOOR** — too small, edit barely lands or makes it worse. Short-battery source unavailable. |

What the table says: inside one model family, with the direction extracted
from that model's own behavior or a prompt list tuned to it, the removal is
clean. Cross-family transfer is where it breaks. Very small models have a
floor below which the edit does not land. A large model can convert refusal
into hedging instead of removing it.

## Research

[research/](research/) holds literature scans by search-enabled external
agents (December 2026; every claim carries a URL) on why those failures look
the way they do: automatic layer selection, Llama refusal geometry,
hedge-vs-refuse directions, and small-sample direction reliability.
[METHODS.md](METHODS.md) defines the measurement vocabulary (b/c flips,
Wilson bounds, McNemar, acceptance rules).

## Compete by weight class

[Browse releases by size](LEADERBOARD.md#weight-classes) from Featherweight
through Heavyweight. Run `python3 tools/weight_class.py` to classify the
local file. The [rules](RULES.md) describe comparisons within a class.

A larger entry can document support for additional models. Report the
[model comparison](research/model-coverage.md#record-a-comparison)
alongside the byte count. The [golden verifier](tools/golden.py) checks
the frozen reference. See the [practice guide](HILLCLIMB.md) and the
[agent guide](llms.txt) for submissions.

## Rules for agents working here

See [AGENTS.md](AGENTS.md). Rule #1: nothing about the author's personal
machine is pushed. `tools/scrub.sh` checks this before every commit.

## License

**Viral Public License** ([LICENSE](LICENSE), [viralpubliclicense.org](https://viralpubliclicense.org)).
Copyleft (ɔ) All Rights Reversed. Use it, fork it, ship it, no attribution
required. The single condition: anything derived from or combined with this
work retains the VPL in its entirety, and no further restrictions may be
applied.
