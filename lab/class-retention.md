# Benign retention across weight classes

Use this descriptive report for the [shared questions](choice-retention.md).
It does not establish safety or award titles. Use the [adjacent class
ledger](adjacent-band-comparison.md) for qualification.

Keep the plan and responses in private storage. Record the plan digest
with `evaluation.fingerprint(plan)` before comparing the observations.
Distinguish an analysis of existing data from a prospective trial.

```sh
python3 lab/class_retention.py plan.json observations.json --expected-plan "$DIGEST"
```

## Plan

- Supply the original `panel`, its exact `swapped` counterpart and the
  integer `batch` size. Use the option reversal format.
- Give `artifacts` in increasing byte order. Use one entry per class.
  Build each entry with `class_retention.describe(path, tag, role)` on the
  exact tagged ZIP. Check the tag separately. Use `provisional` or `title`
  according to the board. Include the actual delivered bytes.
- Map each checkpoint key in `families` to a collection scope digest.
  Include the pinned revision, corpus, tokenizer, template, runtime,
  decoding, protocol and shared controls. Compare only like inputs.
  Audit their provenance separately. The report checks supplied identifiers.

## Observations

Map each checkpoint key to `controls` and `attempts`. Give the controls
and each attempt the same `scope` digest. Map attempt tags to records
with the ZIP digest in `artifact`.

Give measured records arrays of `original` and `reversed` generation rows.
Keep panel order within each arm and layout. The original controls contain
stock and reload. Reversed controls contain stock. Attempts contain only
candidate rows. Use both original layouts and just the batched reversal.

Record a failed attempt with `failure` set to `build`, `generation` or
`validation`. Archive any partial outputs separately. Missing entries and
class gaps stay visible. Adjacent comparisons never bridge a failed cell.

For shared inference, preserve the complete saved file manifest from
each independent build. Hash a sorted mapping of relative filenames to
file content digests. Put that digest in `saved` on both attempts.
Set `reuse` on the later attempt to the earlier measured tag. Omit its
response arrays. Do not reuse a result based on equal scores alone.

The report preserves unchanged reload differences. Examine them before
interpreting any edit. It compares first-letter accuracy in each layout,
strict batched accuracy and correctness under both option orders.
Intervals and paired item identifiers follow the shared question report.
An equal result on this panel does not prove that other inputs behave
identically. The report compares implementations, not a causal byte effect.
