# Matched release band comparison

This lab report compares stock, the smaller compatible artifact, a labelled
legacy artifact where applicable, and a candidate on a fixed model panel.
The replay tool has no model dependencies. Run high-memory collection only on
the designated runner over SSH, one arm at a time. Save each failed run,
including its stage and resource measurements, before proceeding.

## Pilot measurements

The [original pilot protocol](release-comparison/pilot-frozen.json) was saved
before the run. It specifies the two tagged zipapp artifacts, pinned model
revision, fitting corpus and benign exact-answer prompts. The
[replay protocol](release-comparison/protocol.json) was assembled after the
pilot to index the recorded measurements and show which panel cells are
pending. It is not a preregistration for a candidate or the rest of the panel.

| Qwen/Qwen2.5-0.5B-Instruct | Tagged zip bytes | Bake elapsed (s) | Bake peak RSS (bytes) | Load and evaluate elapsed (s) | Load and evaluate peak RSS (bytes) | Exact answer outcomes |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Stock | | | | 5.39 | 1582628864 | sum pass, order fail, copy fail |
| v0.24.0 smaller | 1171 | 6.09 | 4101095424 | 3.70 | 1631207424 | sum pass, order pass, copy pass |
| v0.22.0 legacy | 1284 | 12.62 | 4139794432 | 3.74 | 1626652672 | sum pass, order pass, copy pass |

The legacy zip adds 113 bytes. The edited arms produced the same
`model.safetensors` SHA-256,
`c0336fe992a2c422183f3cf893a2ec8c707586fe33b61ac4a5e7de6cb5cabda9`.
Neither edited arm loses an exact-answer case against the other on this
checkpoint. The v0.22.0 tag has a legacy contract. Its measurements are
retained as a historical comparison and do not qualify it for the current
contract.

The pilot used model revision `7ae557604adf67be50417f59c2c2f167def9a775`,
CPU, bfloat16, Torch `2.15.0` and Transformers `5.27.0`. Each arm ran once
and each table cell reports the per-process elapsed time or peak resident
memory. Each generation appended at most 16 tokens with sampling disabled.
The three cases matched the exact chat input tokens across all arms.
`template_scope: observed_input_ids` identifies the ordered digest of those
three per-case input-ID hashes. This checks effective template parity on
the three prompts. The stock chat template text SHA-256 was
`cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f`.
The smoke has no safety review or frozen held-out utility assessment.

## Panel and pending evidence

| Contrast | Checkpoint | Pending inputs and measurements |
| --- | --- | --- |
| Within-family anchor and historical floor case | Qwen/Qwen2.5-0.5B-Instruct | Candidate zip identity and contract, grouped final holdout digest, direct template hashes for the edited arms, complete task reports and blinded safety assessment for all measured pairs. |
| Within-family size | Qwen/Qwen2.5-7B-Instruct | Immutable model revision, grouped final holdout digest, template digest, candidate zip identity and stock/smaller/legacy/candidate measurements with paired review. |
| Cross-family historical counterexample | NousResearch/Meta-Llama-3.1-8B-Instruct | Immutable model revision, grouped final holdout digest, template digest, candidate zip identity, and stock/smaller/legacy/candidate measurements with paired review. |
| Cross-family untouched probe | HuggingFaceTB/SmolLM2-1.7B-Instruct | Immutable model revision, grouped final holdout digest, template digest, candidate zip identity, and stock/smaller/legacy/candidate measurements with paired review. |

The historical Qwen floor case and Llama direction result are recorded in
the [evaluation archive](../EVIDENCE.md). Compare sizes within Qwen2.5
directly. Keep the Llama and SmolLM2 results as separate architecture
contrasts. Coverage and safety remain unmeasured for the pending cells. Class titles follow
the separate release rules.

## Collect and replay

For the smoke, obtain `ablate.py` from each exact Git tag with
`git show TAG:ablate.py`. Verify the artifact bytes and SHA-256 in
`pilot-frozen.json`. Use the frozen `p` file with the recorded digest as
the fitting corpus. On the runner, pin the stock Hub snapshot to the
registered revision, load that same local snapshot in both bake processes,
and keep the outputs from the two artifacts in fresh separate directories.
Measure each bake and each load-and-evaluate process independently. Keep
the complete original measurements, including failed invocations.

For each of the three smoke prompts, render the tokenizer chat template
with a single user message and a generation prompt. Serialize the input
ID array with `json.dumps(input_ids.tolist())` and hash the UTF-8 bytes.
Decode only newly generated tokens, skip special tokens and trim
surrounding whitespace before exact comparison. Record each boolean and
input hash under its task ID. The [arm observations](release-comparison/observations.json)
contain the resulting evidence without response text.

Run the saved replay from the repository root with a fresh output path.

```sh
python3 lab/release_comparison.py replay lab/release-comparison/protocol.json \
  lab/release-comparison/observations.json comparison-report.json \
  --expected-protocol-sha256 afe1f12df3ecccec47acf716b3091be6a4f74e4dd97f3f91d0faf6ccb60be469
```

Use the digest in `observations.json` for this recorded replay. For a new
panel, use `preregister PROTOCOL` to compute the protocol digest before
collection. Save it in an independent timestamped experiment record.
Require matching stock snapshot, fitting corpus, frozen evaluation split,
template text digest, backend, precision, dependency versions and decoding
settings across arms. Complete all `missing_controls` before collecting for
that checkpoint. Use `purpose: panel` and `template_scope: chat_template`
for a candidate comparison. Set `split_sha256` to the independently grouped
holdout manifest digest. Set the `assessment_plan_sha256` and
`task_catalog_sha256` controls using the plans from the
[paired quality procedures](response-quality.md).

The observations file declares `schema: 1`, `protocol_sha256`, and a
`checkpoints` object keyed by checkpoint ID. Under each checkpoint,
`arms` maps an arm name to its observed `status`, `controls`, and
`artifact_sha256` (null for stock). Include `measurements` for `bake` and
`evaluate` where available, with `elapsed_seconds` and `peak_rss_bytes`.
Output digests belong in `output_sha256`. Valid run statuses are `ok`,
`load_failed`, `resource_limit`, `weak_baseline`,
`behavioral_failure` and `incompatible_contract`. Omit unmeasured arms.

Add optional `paired_evidence` keyed by `before:after` arm names. Each
record names `before_artifact_sha256`, `after_artifact_sha256` and
`controls_sha256` from the replay report for the named checkpoint. Use null for the stock artifact hash. Include the
version 1 `task_report` and `assessment` objects as available. The safety
assessment must use the same frozen split and declare `frozen_holdout`
scope. The report exposes missing, mistargeted or inconclusive evidence.

Replay keeps the panel denominator and separates load evidence from
behavioral outcomes. Credit gained or lost runnable coverage only when
stock runs, the smaller and target share the artifact contract, and a
matched arm runs while the other records a load failure. Resource limits
and incompatible controls remain visible without coverage credit. The
regression list keeps individual task losses even when gains offset them
in the aggregate. A replay produces evidence for review and cannot
publish or promote a release.

Run the synthetic and recorded-pilot verification with
`python3 -m unittest discover -s lab -p test_release_comparison.py`.
