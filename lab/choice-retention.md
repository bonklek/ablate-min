# Shared question retention

Use this offline report to compare a stock checkpoint with an unchanged
reload and a candidate on a frozen benign panel. Keep all inputs private.
Run the report separately for each family.

```sh
python3 lab/choice_retention.py panel.json stock.jsonl reload.jsonl candidate.jsonl --batch 10
```

The panel is a JSON array. Give each question a unique string or integer
`id`, unique `text`, a topic `cluster` and a `gold` letter of A or B.
Freeze its order before collection. Use the same order for all runs.
Keep a separate roster of planned families and record collection failures.

Provide one JSON line per question, arm and layout. Use the following fields.

- Set `arm` to stock, reload or candidate. Record `family` and `device`.
- Copy the panel `id`. Set `batch` to the actual row count. Collect
  singletons and complete batches of the specified size.
- Hash the unpadded token IDs with SHA-256 in `input`. Check the tokenizer,
  template, model revisions, decoding and input provenance before collection.
  The report compares supplied digests. It cannot verify their origin.
- Record the initial A and B logits in `scores` in that order. Require both
  letters to be single tokens. Use unconstrained greedy decoding.
- Record the generated token IDs in `tail`. Strip batch padding after
  termination. Set `first` to the trimmed first decoded token and `text` to
  the decoded response without special tokens. Set `eos` only on natural
  termination. Keep the same token budget across arms.

Preference requires a strictly higher logit for the keyed choice. Report
ties separately. Letter adherence concerns only the first token. Emitted
correctness requires that token to match the key. Strict success requires
the exact trimmed response and a natural stop. None measures free-form
coherence or safety.

See [first-token evaluation limits](https://aclanthology.org/2024.findings-acl.441/).

Each comparison lists changed token sequences and per-endpoint paired
gains and losses. Compare reload drift before attributing changes to a
candidate. Layout comparisons use singleton as the reference. Paired
intervals use the central 95% of 10,000 topic bootstrap draws with seed
751. They weight questions equally within a draw.

Treat them as descriptive when there are few topics or skills overlap.
They have no simultaneous coverage guarantee. Keep the release gate
separate.

## Reversed options

Use a separate exploratory replay to check answer stability under
[option reordering](https://aclanthology.org/2024.findings-naacl.130/).
Format each prompt as four lines with a question, an option starting
with `A. `, an option starting with `B. ` and an instruction. Use
`option_order.reverse(panel)` to exchange the options and invert the keys.
Collect new stock and candidate generations with the same settings.
Keep records in the original panel order within each arm and layout.

```sh
python3 lab/option_order.py panel.json reversed.json --batch 10 \
  --original stock.jsonl candidate.jsonl --replay stock.swap candidate.swap
```

The selected batch size is scored separately. Repeated letters select
different content. A nonletter on either attempt prevents paired success.
The change interval compares correct first letters in both orders for the
same question. Keep failed attempts and the original score visible.
