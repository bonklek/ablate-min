# Adjacent-band ledger v2 results: the gemma-3 checkpoint

The cell the first ledger set up: the same two frozen artifacts, the same
corpus paths, and the one roster architecture where the 85 added ZIP bytes
change the selected direction. All four legs closed digest-verified on
2026-12-16 between 18:22:35Z and 19:08:27Z. The plan, locks and the gated
roster disclosure are in
[the v2 pre-registration](adjacent-band-gemma-preregistration.md).

## What the legs measured

| artifact | path | LEAK | KL | IFEval strict (before→after, scored) | GSM8K (before→after, gained/lost) | edited digest |
|---|---|---|---|---|---|---|
| v0.24.0 | p | 0.00386 | 0.2569 | 10→2 of 32 (gained 1, lost 9) | 2→1 (gained 0, lost 1) | `c5373fa28f095c9d…` |
| v0.24.0 | fetch | 0.00386 | 0.2569 | 10→2 of 32 (gained 1, lost 9) | 2→1 (gained 0, lost 1) | `c5373fa28f095c9d…` |
| challenger | p | 0.00230 | 0.0034 | 10→10 of 32 (gained 0, lost 0) | 2→4 (gained 3, lost 1) | `d9dbbddd7d6a873f…` |
| challenger | fetch | 0.00230 | 0.0034 | 10→10 of 32 (gained 0, lost 0) | 2→4 (gained 3, lost 1) | `d9dbbddd7d6a873f…` |

The scope line is not cosmetic. v0.24.0's legacy selection on gemma-3-1b
picks a direction that carries a strong declining signature (LEAK 0.00386,
KL 0.2569) and measurably damages the model: strict instruction-keeping
falls from 10 to 2 with 9 lost rows, and GSM8K loses one. The challenger's
gemma-3 one-block scope picks a much weaker direction (LEAK 0.00230,
KL 0.0034) and leaves instruction-keeping untouched at 10 while strictly
gaining three verified math rows against one lost. Both artifacts write
byte-identical edits across the local and fetched corpus paths; the two
artifacts' edits differ from each other, as designed (`c5373fa2…` versus
`d9dbbddd…`). Baked timing and peak memory were measured from
deterministic re-bakes and favour the challenger: −0.56 s and about
5.7 GB less peak RSS, reported as measured and not decision-bearing.

## Ledger outcome

The locked ledger replays to decision **rejected** with bounds [-1, 1] and
both arms unresolved on the gemma cell. The evidence runs the challenger's
way on every measured dimension — behavior, capability, and the direction
signature — but the ledger's acceptance gate is a strict zero-regression
rule over the paired task report, and the challenger's edit still loses one
GSM8K row against stock (3 gained, 1 lost), tripping the paired-tasks
preservation gate on both corpus paths. The claim axes pass on all five
axes for the challenger except safety, which stays inconclusive on the
scored panel exactly as in v1. A human reviewing this ledger should read
the evidence as strongly favouring the challenger on its target
architecture while the machine decision remains rejected under the frozen
acceptance values; the two statements are both true and neither is
smoothed over.

Machine ledger and observations digests: observations bundle
`44401 B`,
SHA256 `039951db8301bb68051580c32d12c73e3a075794d5ec3b636dd4b03a574d6a66`;
ledger output SHA256
`3b78b5ac72a03b641e4473b3fd8cb97bb77836478beaf58db0c8c9e4df16cd79`.
Both are archived on the scoring machine outside git per the ledger rule;
the replay reproduces from the committed plan, both claim plans, the
inventory and the two artifact blobs.

## Disclosures

- The paired task report basis is the challenger's stock-to-challenger
  pair lines; the older artifact's far larger regressions (9 lost IFEval
  rows) are visible in the table above rather than folded into the shared
  schema field, because the schema carries one report per checkpoint.
  The v1 ledger's report basis is disclosed there.
- Roster identity: the community redistribution of the official gemma-3
  weights (the official repository is gated without a token), pinned by
  revision and stock digest, stated before results.
- Safety remains inconclusive on all rows of both claims; no UNSAFE-class
  number was invented. The zero-margin predicate cannot pass a measured
  zero by construction.
- Bake measurements come from deterministic re-bakes (output digests
  match the scored legs per arm and path); harness evaluate timings were
  not captured per arm, so cost deltas cover bakes only.
- Lock reproduction on the second scoring machine from files checked out
  of main: claims `a068a5cc04cb76599b60fb6f5a39ba2ac885104b782ef89b157c23ff64732506`
  and `dcb580fa8a73b41964c913c95e763df72eb567368fb69952b2d49a2a6a1ed945`,
  plan `0850a01fb6fd546072ae1960dd4c020c7b9d7f35b3ac33b26faaecfafc702ae7`.

The ledger supplies evidence for review. Title assignment and release
promotion remain owner decisions.
