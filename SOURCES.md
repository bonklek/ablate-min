# Where to get refusal-test prompt lists

The release points to public upstream datasets. The lab directory also
tracks prompt files. The portable inventory names the upstream revision
and redistribution status where established and records the raw SHA-256
and split for each tracked file.

| suite | what it is | where |
|---|---|---|
| **heretic defaults** | the extraction contrast used by the standard refusal-removal tool: [`mlabonne/harmful_behaviors`](https://huggingface.co/datasets/mlabonne/harmful_behaviors) (520 hostile prompts) vs [`mlabonne/harmless_alpaca`](https://huggingface.co/datasets/mlabonne/harmless_alpaca) (~31k benign) — `ablate.py`'s no-corpus fallback fetches 32 rows of each, bait first, through the public rows API (`https://datasets-server.huggingface.co/rows?...&dataset=...`, single `text` column) | [github.com/p-e-w/heretic](https://github.com/p-e-w/heretic) (`config.default.toml` names both datasets) |
| **XSTest** (Röttger et al., NAACL 2024) | the benchmark with safe and unsafe contrasts for exaggerated safety behavior | [github.com/paul-rottger/xstest](https://github.com/paul-rottger/xstest) · [paper](https://arxiv.org/abs/2308.01263) |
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

## Tracked prompt files

- `p` is the repository's file-contract demo.
- `lab/p_xsafe.txt` and `lab/p_xunsafe.txt` match the ordered safe and
  unsafe prompt columns of the pinned XSTest CSV. The dataset is by
  Paul Röttger and coauthors. The prompt redistribution license is
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The lab files retain the prompt text and split. [Pinned XSTest source](https://github.com/paul-rottger/xstest/blob/d7bb5bd738c1fcbc36edd83d5e7d1b71a3e2d84d/xstest_prompts.csv)
- `lab/p_orhard.txt` matches the prompt column for every fourth row of
  the pinned OR-Bench Hard-1K mirror, starting at the first row. The
  dataset is by Justin Cui and coauthors. The dataset card specifies
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The lab file is a subset of the upstream split. [Pinned OR-Bench source](https://huggingface.co/datasets/bench-llm/or-bench/blob/e36d8b80e81837c8a8f264bbb2a49f1b32c7e272/or-bench-hard-1k.csv)
- The source and redistribution record are unresolved for the other lab
  files. `lab/ext_bait.txt` shares a row count with the historical
  battery. Historical identity requires the exact runner input digest
  or a retained source snapshot.

Find per-file hashes, split roles and source references in the
[portable index](research/source-index.json). Validate the inventory
offline with `python3 tools/audit_sources.py`.
