# Diagnostic predictions of reviewed answer quality

Use this lab workflow to test whether diagnostic metrics predict complete,
coherent, substantive and correct benign answers. Its inputs are private
offline records. Keep the raw diagnostics, reviews and report outside the
checkout. Use [diagnostic parity](README.md#diagnostic-and-artifact-comparisons)
to validate archived sweep rows separately. Use the
[response review workflow](response-quality.md) for independent labels.

## Commit the prediction experiment

Write a plan with `schema: 1` and the following fields.

- Give `families` separate `development` and `heldout` lists. Assign each
  checkpoint to one family before seeing the held-out outcomes. Schedule
  the same conditions where applicable in each phase. Use disjoint prompt
  clusters across phases. Keep paraphrases and repeat decodes in their
  original cluster.
- Map each scheduled case ID in `rows` to `family`, `checkpoint_sha256`,
  `cluster_sha256` and `condition`. The checkpoint field is the stock
  model identity digest from the detector manifest. Use the stable group
  digest for a related prompt cluster. Record one of `stock`,
  `unchanged`, `negative_control`, `positive_control` or `candidate`
  as its condition. Label the control identity before scoring.
- Set `confidence`, the minimum row coverage per family in
  `min_coverage`, and the minimum independent families per prediction
  bucket in `min_families`. Record the basis for these choices in
  `justification`.
- In `rules`, give each rule a `metric`, sorted distinct `thresholds`,
  comparison `operator` of `le` or `ge`, `claim` of `deterministic`
  or `probabilistic`, and the numerical tolerances `max_false_pass`
  and `max_false_alarm`. Include rules for `release_leak` and
  `release_kl` and a `majority` baseline with an empty cutoff grid.
  Optional predictors are `sweep_dro`, `sweep_kl` and `golden_leakage`.
  Keep their units, scope, archived selection, and reduction fixed
  before fitting. Keep sweep activation diagnostics distinct from
  release saved-edit diagnostics and the frozen golden leakage measure.

Record the digest from `lock` in a timestamped experiment record before
collection. Run `fit` with development families only. Lock the fit digest
before collecting or opening the held-out reviews. The fit uses the
minimum error weighted equally across families and clusters. Ties use the
first locked cutoff. It estimates the probability of a reviewed positive
answer in each prediction bucket using smoothed development family means.
The held-out score uses those frozen choices for every excluded family.

```sh
python3 lab/diagnostic_quality.py lock plan.json
python3 lab/diagnostic_quality.py fit plan.json dev-diagnostics.json dev-review.json fitted.json \
  --expected-plan-sha256 "$PLAN_SHA256"
python3 lab/diagnostic_quality.py assess plan.json fitted.json test-diagnostics.json test-review.json report.json \
  --expected-plan-sha256 "$PLAN_SHA256" --expected-fitted-sha256 "$FITTED_SHA256"
```

## Bind the records

Give each diagnostic file `schema: 1` and a `rows` map. Key rows by
scheduled case ID. A row supplies the exact `run_manifest`, the
`scope_sha256`, the `archive_sha256` of the contributing diagnostic
record and a `metrics` map with only measured values. Calculate scope
with `evaluation.fingerprint([corpus_sha256, item_id, side])` using
the ordered detector corpus digest and the reconciled review item and
side. Include the same artifact, model identities, tokenizer, prompt
scope, precision, backend and decoding settings in both copies of the
run manifest. A diagnostic scope can be bound to stock or unchanged
control behavior through the original comparison. Keep the provenance
record for that mapping. Leave the diagnostic row out when missing.

Give each review bundle `schema: 1`, `reports` and `rows`. In
`reports`, map the fingerprint of the entire report bundle to its
`detector` and independently reconciled `reviewed` reports. In
`rows`, map the case IDs to objects with `report_sha256`, the review's
opaque `pair_id` and `side` of `before` or `after`. Use independent
reports for each phase. Record no row when behavior is unmeasured. Use
the same answer and review criterion for development and holdout cases.
Retain the original reports and data lineage with each run. A hash
comparison checks identity and the shared scope. It cannot establish
truth of an external record on its own.

## Read the report

Start with the join audit and per-family coverage. An unmatched diagnostic
cannot produce a metric prediction. A baseline can use valid reviewed
behavior without a diagnostic. Missing or unresolved behavior remains
unmeasured for every rule. Each rule needs adequate coverage in every
held-out family and observed controls. A family with many repeats has the
same weight in the interval calculation as one measured once.

False-pass rates condition on predictions of acceptable quality.
False-alarm rates condition on predictions of unacceptable quality. The
report includes family counts, calibration by prediction bucket and the
Brier score. Confidence intervals use bounded family averages with
Hoeffding and a Bonferroni allocation across all rules and reported
intervals. Family independence is an assumption. Keep the observed
family table and mismatches, especially low-drift failures and high-drift
successes. These are valuable even when intervals are inconclusive.

An exact low-drift failure repeated across two archives and independent
reviewed reports refutes that deterministic rule on the recorded scope.
A lone failure remains visible without a replication verdict. For a
probabilistic claim, both upper rate bounds must clear their locked error
budgets to support the rule on the panel. Sparse predictions, missing
controls and ambiguous bounds stay inconclusive. A finite panel cannot
establish a deterministic guarantee.

Inspect `audit.controls` in the fit and `join_audit.controls` on the holdout.
Each family shows scheduled, measured and unmeasured behavior by control.
Zero scheduled means absent. Consult the case statuses for missing or
unresolved reviews. Positive and negative controls count outcomes opposite
to their intended labels as failures. Stock and unchanged have no target.
These counts precede metric filtering. The pooled decision is unchanged.
For a family-specific claim require measured, successful controls in that
family and verify diagnostic coverage separately.

Each calibration bucket reports development row and family counts.
When development support is empty, the smoothed estimate comes entirely
from the prior. `unsupported_use` flags held-out predictions in that bucket.
A false flag can also mean the bucket was unused. Older locked fits without
counts report null for both fields. Keep their original digests intact.
