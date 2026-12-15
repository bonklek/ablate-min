# Isolating masked chat padding

Use this single-case follow-up when [paired chat batches](batching-pairs.md)
show different answers for one case. Reuse the frozen case, active-token
digest and token cap. Take the pad count from the earlier report.

```sh
python3 lab/isolate_chat_padding.py \
  --model "$STOCK_MODEL" --revision "$STOCK_REVISION" \
  --cases "$PRIVATE_CASES" --case "$CASE_ID" --output "$PRIVATE_REPORT" \
  --expected-input-sha256 "$ACTIVE_INPUT_SHA256" \
  --batch-sizes 1 4 --left-pads 0 "$OBSERVED_LEFT_PAD" \
  --seeds 1234 1235 --max-new-tokens 40
```

The two factors are batch size and the count of masked tokens at the left
edge. Every row in a batch copies the same active tokens and attention
mask. Size one and zero padding provide the controls. The run hashes the
active tokens and the full input IDs and attention masks. It records each
duplicate output separately and compares generated tokens, decoded text,
and termination. Forced EOS is disabled. Natural EOS and cap exhaustion
remain separate outcomes.

Run high-memory checks on the designated reference runner over SSH, one
at a time. Use a pinned, cached stock snapshot. A supplied checkpoint
directory runs as a separate arm identified by a content fingerprint.
Check exact template and token parity before comparing it with stock.
Retain the checkpoint conversion and artifact records outside the
collector.

The reported differences are descriptive output changes for one prompt.
A padding difference at fixed batch size separates this factor from
companion content. It does not identify an internal cause. Recheck the
same setting from a fresh process before interpreting repeatability.

Keep case files, reports and logs outside Git. Reports include private
case IDs and raw decoded responses.
