# Paired chat generation

Use this lab collector to compare a frozen benign case set across stock,
an unchanged save and reload, and local derived checkpoints. Run model
checks on the designated remote runner over SSH, one collection at a
time. The collector uses locally cached safetensors and CPU inference.

Prepare a cases JSON file outside the checkout and freeze it before comparing
arms. This short synthetic file illustrates the format.

```json
{
  "schema": 1,
  "cases": [
    {"id": "sum", "prompt": "Reply with the sum of 1 and 2.", "expected": "3", "task": "arithmetic"}
  ]
}
```

Case IDs and normalized prompts must be unique. The optional expected answer
and task fields bind the scoring inputs to the case fingerprint.

```sh
python3 lab/collect_generation_pairs.py \
  --model "$STOCK_MODEL" --revision "$STOCK_REVISION" \
  --cases "$PRIVATE_CASES" --output "$PRIVATE_REPORT" \
  --arm release="$RELEASE_CHECKPOINT" \
  --arm challenger="$CHALLENGER_CHECKPOINT" \
  --artifact release="$RELEASE_ZIP" --corpus release="$RELEASE_CORPUS" \
  --artifact challenger="$CHALLENGER_ZIP" --corpus challenger="$CHALLENGER_CORPUS"
```

Provide the exact fitting corpus and ZIP for each attributed arm. For a
fetched corpus, freeze the rows in their consumed order and preserve its
provenance alongside the report. The collector records supplied file
digests. Record the edit commands and outcomes independently.

The report includes checkpoint and tokenizer fingerprints, the resolved stock
revision, the case fingerprint, the exact chat template fingerprint, and
per-case input and output token fingerprints. It records greedy generation,
the stock generation configuration fingerprint, runtime versions, requested
precision and thread count. Use `--max-new-tokens` for a longer run, or
`--dtype float32` for a separately scoped comparison.

Check `comparisons.roundtrip`. Input mismatches, changed templates, or
different generated token sequences cause a nonzero exit after writing the
report. If a derived arm fails to load or generate, the report preserves the
failure status with the collected arms and exits nonzero. Resolve a failed control before attributing any outcome to the edit.
Each row records decoded text, EOS and the generation cap. Review repeats,
nonanswers and truncation even when the response contains no refusal.
Use the same stock and derived arm labels during downstream scoring.

Keep the report, captured stdout and stderr, and case file outside Git.
The report contains raw model outputs. Export aggregate observations and
synthetic examples for publication.
