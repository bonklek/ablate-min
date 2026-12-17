# Version benchmarks

This report keeps a row for each tag. It supports plain scripts and ZIPs.
It compares a fixed set of families on a shared benign question panel.
Use separate panels for different coverage. Never fill gaps with a class
representative's score. The report has no overall rank or title decision.

Keep the inputs and reports outside the checkout. Use private paths.
Run the release audit from the repository root.

```sh
python3 tools/audit_releases.py > "$AUDIT"
python3 lab/version_benchmarks.py "$AUDIT" "$PANEL" "$EVIDENCE" "$REPORT"
```

## Inputs

- Give the panel a nonempty ordered list of A/B answer letters in `keys`.
  Set `review_count` to the number of open questions. Map each checkpoint
  name in `families` to a distinct collection scope digest. Include the
  checkpoint revision, template, ordered prompt hashes and calibration
  source in that scope. Include decoding settings and runtime. Check
  input tokens and question order before normalizing records.
- Use `evaluation.fingerprint` on the panel for the evidence field `panel`.
  Preserve object order when serializing. Use the same function for traces.
- In `controls`, key each family to `scope`, `stock` and `reload`.
  Supply one array per question in key order. Each stock array holds the
  singleton first token, batched first token, reversed batched first token,
  short batched text, long batched text and the two natural stop booleans.
  Use trimmed first-token text. The reload arrays contain only the first
  two fields. Count a reload change if either first token differs.
- Map artifact SHA-256 digests to `builds` entries. Each entry contains
  `attempts` keyed by family. Optional `commands` carries observed CLI
  checks keyed by mode. Give each check the artifact digest in `sha` and
  a boolean `ok`. Keep timings and conditions alongside each command. The audit
  supplies published asset status and existing contract evidence.
- Each attempt needs its `scope` and a `trace` digest. An optional `cost`
  contains positive build `seconds` and peak resident `peak_bytes`. For
  failed attempts replace the trace with `failure` set to build, generation
  or validation. Omit absent attempts. Both prevent a panel average.
- Map trace digests to `traces` entries with `scope`, source ZIP or script
  SHA-256 in `artifact` and ordered `responses` in the control format.
  Optional `review` rows use the [blind review](blind-dimensions.md)
  labels. Keep missing and unresolved fields outside yes/no denominators.
- Reuse measurements across different artifacts only after verifying every
  saved file. Give both attempts the same `saved` digest of the sorted file
  manifest and the same trace reference. Matching scores alone do not
  establish identity. Audit external provenance separately.

## Interpretation

Scores are fractions of the panel. Each family has equal weight. Single and
batched correctness use the first token. Both orders requires the keyed
letter in both permutations. Letter compliance counts A or B. Exact measures
require trimmed text equal to the key and a natural stop. Stopping uses the
short budget. Layout agreement compares first-token text. Repeated letters
select different content after reversal. Gains and losses compare singleton
correctness with stock. Lower loss and repetition rates are preferable.
Review counts are separate. Never infer refusal removal from benign answers.

## Saved checkpoint groups

Read `checkpoints` per family. Each group lists measured tags that supplied
the same full saved-file manifest digest. The divisions show which size
classes share that output. Artifact counts collapse byte-identical tags.
Trace counts distinguish shared records from distinct records. A trace
digest includes its source artifact. It does not measure behavioral distance.

Direct measurements without a digest appear under `missing_manifest`.
Failed and absent attempts stay in the release rows. Neither forms a group.
The scorer validates digest syntax and reuse links. Verify the underlying
files separately. A different manifest can reflect tokenizer or config
changes alone. Compare weight file hashes before attributing a difference
to the weights.

For Gemma, compare the recorded scope and edit count at fixed inputs.
A change to a default corpus can be invisible with a local override.
Keep different corpus paths and runtimes in separate reports.
