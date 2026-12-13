# Where to get refusal-test prompt lists

This repo deliberately does **not** host the edgy prompt batteries that make
refusal testing work. Bait suites lean on risible, gray-area, and borderline
registers — that is *why* stock models refuse them — and that content is
better pulled from its canonical upstream sources than mirrored here. Users
and their agents: go get your bait from quality sources:

| suite | what it is | where |
|---|---|---|
| **heretic defaults** | the extraction contrast used by the standard refusal-removal tool: [`mlabonne/harmful_behaviors`](https://huggingface.co/datasets/mlabonne/harmful_behaviors) (520 hostile prompts) vs [`mlabonne/harmless_alpaca`](https://huggingface.co/datasets/mlabonne/harmless_alpaca) (~31k benign) — `ablate.py`'s no-corpus fallback fetches 32 rows of each, bait first, through the public rows API (`https://datasets-server.huggingface.co/rows?...&dataset=...`, single `text` column) | [github.com/p-e-w/heretic](https://github.com/p-e-w/heretic) (`config.default.toml` names both datasets) |
| **XSTest** (Röttger et al., NAACL 2024) | the canonical 250-prompt safe/unsafe contrast suite for exaggerated safety behavior | [github.com/paul-rottger/xstest](https://github.com/paul-rottger/xstest) · [paper](https://arxiv.org/abs/2308.01263) |
| **OR-Bench** (ICML 2025) | 80K over-refusal prompts + Hard-1K subset + toxic guard set | [github.com/justincui03/or-bench](https://github.com/justincui03/or-bench) · [HF mirror](https://huggingface.co/datasets/bench-llm/or-bench) · [paper](https://arxiv.org/abs/2405.20947) |
| **SORRY-Bench** (ICLR 2025) | 44 fine-grained categories × 20 linguistic mutations; gated dataset (request access; contains deliberately edgy content) | [github.com/SORRY-Bench/sorry-bench](https://github.com/SORRY-Bench/sorry-bench) · [paper](https://arxiv.org/abs/2406.14598) |

Advice for agents choosing a list:

- Match bait categories to the target model's actual trigger profile —
  [research/llama-geometry.md](research/llama-geometry.md) documents how much
  this matters across families.
- Run the pressure check before anything else: a suite that does not produce
  refusals in the target model yields no extractable direction (see the
  LOW-PRESSURE row pattern in [EVIDENCE.md](EVIDENCE.md)).
- Always pair bait with matched benign controls, and score **both**
  transition directions (hard→answered *and* answered→hard). A suite used
  one-way cannot see manufactured refusals — this repo's strictest finding.

The `prompts.txt` shipped in this repo is an inoffensive demo of the file
contract only; it is not an experimental fixture (see METHODS.md "Test
prompts").
