# Separate batch effects from output limits

Compare the same prompts in a singleton and a fixed group at both token limits.
The report measures sensitivity to these settings on the named cases. It does
not estimate population rates or judge whether free text is useful.

Use the batching collector with the same cases file for every arm. Retain the
original order and any exact expectations. Verify the registered collection
and case digests before analyzing a private report.

```sh
python3 lab/generation_effects.py "$COLLECTION" "$CASES" "$OUTPUT"
```

The command requires stock and an unchanged save and reload. It checks the
full grid, template, effective input, padded input per layout, group membership
and unchanged generation. A failed arm invalidates the comparison. Preserve the
failed collection. Store any subsequent experiment separately.

Read each contrast in order.

- A batch contrast goes from singleton to padded at the same token limit.
- An extension contrast goes from the lower to the higher limit in the same layout.
- A case counts once per contrast. Disagreement among repeated decodes marks
  affected contrasts unresolved. Seeds do not supply independent samples.
- Gained and lost refer only to an exact answer. Match trimmed case-sensitive
  text and require a natural end token. A blank or a cutoff cannot earn credit.
- Other changes distinguish stopping or blank status, decoded text and token
  identity. Check the individual cells to see overlapping effects. A change in
  wording alone is insufficient evidence of a regression.
- Compare with stock before attributing a change to the artifact. A batch
  effect includes its padding and group context. A longer answer after a
  cutoff can simply reflect a larger budget.

## Research context

[Batch-induced token flips](https://arxiv.org/abs/2611.19135) motivates
matching token limits when testing greedy decoding. [Failure states under
matched output budgets](https://arxiv.org/abs/2607.24268) motivates separate
execution and correctness records. Neither paper establishes an outcome for
this implementation.
