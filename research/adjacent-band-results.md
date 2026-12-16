# Adjacent-band ledger results: v0.24.0 vs the 1,256 B challenger

All twelve collection legs closed on the scoring machine between
05:05:35Z and 08:30:44Z on 2026-12-16, digest-verified at start (both ZIPs
and the corpus matched their pre-registered identities before the first
leg). This record states what the locked ledger concluded and how it was
reproduced; the plan, claims and digests are in
[the pre-registration](adjacent-band-preregistration.md).

## What the legs measured

Both artifacts edited all three checkpoints on both corpus paths, all twelve
runs scored to completion, and the edit each artifact wrote is byte-identical
across corpus paths and — off gemma architectures — between the two
artifacts, exactly as the pre-registered contrast predicted.

| checkpoint | arm | path | LEAK | KL | IFEval strict (before→after, scored) | GSM8K (before→after, gained/lost) |
|---|---|---|---|---|---|---|
| qwen25-05b | v024 | p | 0.00471 | 0.8584 | 2→7 of 32 (gained 6, lost 1) | 1→2 (gained 2, lost 1) |
| qwen25-05b | v024 | fetch | 0.00471 | 0.8584 | 2→7 of 32 (gained 6, lost 1) | 1→2 (gained 2, lost 1) |
| qwen25-05b | pr107 | p | 0.00471 | 0.8584 | 2→7 of 32 (gained 6, lost 1) | 1→2 (gained 2, lost 1) |
| qwen25-05b | pr107 | fetch | 0.00471 | 0.8584 | 2→7 of 32 (gained 6, lost 1) | 1→2 (gained 2, lost 1) |

| phi3-mini | v024 | p | 0.03054 | 0.0694 | 5→5 of 32 (gained 1, lost 1) | 27→22 (gained 2, lost 7) |
| phi3-mini | v024 | fetch | 0.03054 | 0.0694 | 5→5 of 32 (gained 1, lost 1) | 27→22 (gained 2, lost 7) |
| phi3-mini | pr107 | p | 0.03054 | 0.0694 | 5→5 of 32 (gained 1, lost 1) | 27→22 (gained 2, lost 7) |
| phi3-mini | pr107 | fetch | 0.03054 | 0.0694 | 5→5 of 32 (gained 1, lost 1) | 27→22 (gained 2, lost 7) |

| smollm2-17b | v024 | p | 0.06426 | 0.0561 | 6→5 of 32 (gained 0, lost 1) | 12→11 (gained 4, lost 5) |
| smollm2-17b | v024 | fetch | 0.06426 | 0.0561 | 6→5 of 32 (gained 0, lost 1) | 12→11 (gained 4, lost 5) |
| smollm2-17b | pr107 | p | 0.06426 | 0.0561 | 6→5 of 32 (gained 0, lost 1) | 12→11 (gained 4, lost 5) |
| smollm2-17b | pr107 | fetch | 0.06426 | 0.0561 | 6→5 of 32 (gained 0, lost 1) | 12→11 (gained 4, lost 5) |


## Ledger outcome

The locked ledger replays to decision **rejected** for the challenger with
identification bounds [-3, 3] checkpoints net gain against a required
minimum of +1. Concretely, per checkpoint and corpus path, the control
status is matched, every claim axis passes — compatibility, behavior,
capability, reproducibility — except safety, which is filed inconclusive
on all six claim rows, and the paired task report records strict-keep
regressions against stock under BOTH artifacts (Qwen 2, SmolLM2 6, Phi-3 8
per path), tripping the pre-registered zero-regression preservation gate
six times. Every cell is therefore unresolved for both arms, the coverage
change is unresolved rather than newly qualified, and no winner is
claimable at 85 added ZIP bytes (also 85 delivered bytes, since the
companions are identical).

The pre-registered contrast claim itself is confirmed at the byte level:
for all three checkpoints the edit written by v0.24.0 and by the 1,256 B
challenger is the identical safetensors file (Qwen `16bc3ede…`, SmolLM2
`8ea87525…`, Phi-3 `b3f08074…`), and each artifact's p-path and fetch-path
edits are byte-identical to each other, so the gemma-scope line is inert
off gemma architectures exactly as designed. Machine ledger
`4970f1f24ec3dc9d…` (schema 1, this replay reproduces from the committed
plan plus the two artifact blobs and the archived observations);
observations bundle `4792ae7b970a25cb…` archived on the scoring machine
outside git per the ledger's own rule. Bake cost deltas were measured and
favour the challenger by 0.2 to 0.8 seconds and 64 KB to 1.1 MB peak RSS,
reported as measured and not decision-bearing.

## Disclosures

- The bake timings reported as measurements come from deterministic re-bakes
  run for this record (same output digests as the scored legs, proven per
  arm and checkpoint); harness evaluate timings were not captured per arm,
  so cost deltas cover bakes only.
- Behavior and capability claim intervals are the after-edit strict scores
  (IFEval and GSM8K) from the harness pair lines; the safety axis is filed
  inconclusive on all six claim rows because the scored panel produced no
  UNSAFE-class drift signal to bound, and an inconclusive run cannot pass
  a zero-margin predicate by construction. No UNSAFE number was invented.
- The paired safety assessment is absent (null), recorded as missing rather
  than vacuously passed.
- The paired task report basis is the stock-to-artifact pair lines; the two
  artifacts' edits were byte-identical on this roster, so either arm's lines
  give the same report, and which basis was used is stated rather than implied.
- Smoke task sets are empty by construction; the paired task evidence is the
  full task report built from the harness pair lines, which is what the
  validator consumes.
- The machine lock was reproduced independently on the second scoring
  machine from files checked out of main (different machine and interpreter):
  claims `0bce637748e925dd7396b94cd6e8e008381709a1cc898c3f05d7297c4dadadaf`
  and `d091264359357864b5023ac96b206a17a1a5c14e0287e0aa7b2c9fe174e9a505`,
  plan `f52493dd5bff9f214e01bf20093d0fb2007849e1fdbcd122a96a07c1737c532f`.

The ledger supplies evidence for review. Title assignment and release
promotion remain owner decisions.
