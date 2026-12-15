# Claims for a frozen artifact

Use the same inventory schema as [architecture coverage](architecture-coverage.md).
Use a private copy when the panel contains reserved families. Each checkpoint ID
must occur exactly once in the plan, including the excluded population.

Run from the repository root. Keep inputs and reports outside the checkout.

```sh
python3 lab/claim_registry.py lock "$INVENTORY" "$PLAN"
python3 lab/claim_registry.py assess "$INVENTORY" "$PLAN" "$RESULTS" "$REPORT" \
  --expected-lock-sha256 "$LOCK"
```

Record the first command's digest independently before inspecting results. A
digest detects edits against that record. It cannot prove a timestamp, reviewer
independence or the truth of the supplied attestations.

## Plan

Use schema 1. Provide a named claim, artifact_sha256, analysis_sha256,
companions (a mapping of companion names to SHA-256 digests, possibly empty),
required_runs (at least two) and roster. Each eligible entry has eligible
set to true, a pinned model revision and configuration_sha256. The configuration
binds the model, tokenizer, corpus, backend, decoding and reviewer protocol.
Each excluded entry needs eligible set to false and a reason.

Give each of compatibility, behavior, capability, safety and reproducibility
an endpoint and a finite margin in predicates. Use higher-is-better bounds.
Negate both the margin and the reversed interval for lower-is-better outcomes.
Compatibility uses categorical observations and ignores the numeric margin.

## Evidence

Use schema 1. Include lock_sha256 and an observations list.
Each observation names checkpoint, axis, status, evidence_sha256, revision,
artifact_sha256, analysis_sha256 and configuration_sha256. Use one observation
per checkpoint and axis. Keep unbound historical source digests in a separate
historical_sources list. These never count as trials.

A passed or failed observation needs runs. Each run needs its own run_sha256,
independent and control_valid attestations set to true, and either a result
(compatible or incompatible) for compatibility or an interval of lower and
upper bounds from the registered analysis. Distinct process logs alone do
not establish independent samples. Keep replication separate from the sample
size of each interval. Never treat two decodes as two independent studies.

Unknown evidence remains untested. Report unsupported, weak_baseline,
contaminated, resource_failure, invalid_control and inconclusive explicitly.
A conflict between the declared verdict and a bound stays inconclusive.
A confirmed failure applies only to its predicate and locked scope. The
strongest positive verdict is supported_on_panel.

See [the synthetic fixture](test_claim_registry.py) for complete inputs.
