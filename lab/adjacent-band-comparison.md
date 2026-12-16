# Adjacent-band coverage accounting

This ledger compares exact ZIP artifacts on a frozen checkpoint roster. It
extends the [matched pilot](release-comparison.md) with independent local
and fallback paths, a stock save and reload control, and
[registered claim](claim-registry.md) outcomes. It reports a fixed-panel
comparison. The experiment cannot isolate the effect of byte size when the
implementations differ.

## Artifacts

Start with the tagged v0.24.0 ZIP and the 1,256-byte Gemma scope challenger
from [PR #107](https://github.com/bonklek/ablate-min/pull/107). Its merged
commit is `c8afafbbcb3c4bdbe3678f5933e998ca8ce23e92`. The subsequent tagged
v0.25.0 ZIP includes additional CLI changes. A comparison of the two tags
uses a separate lock. See the [title board](../WEIGHTCLASSES.md) for existing
titles.

Measure the complete ZIP files. Pin their full hashes and record the role
of each as `working_candidate`, `tagged_release` or `tagged_title_holder`.
A tagged role needs a tag and its pinned commit. An existing title needs
the digest of its title evidence. Include the measured bytes and digests
of every required delivered companion. Report external calibration data by
path, including its effective byte count, source and digest.

The ledger reports ZIP bytes and delivered bytes separately.

## Lock

Create a schema 1 plan. The synthetic fixture in
[test_adjacent_band_comparison.py](test_adjacent_band_comparison.py) builds
a complete example.

| Field | Content |
| --- | --- |
| `artifacts` | `smaller` and `larger`, each with an ID, contract, bytes, SHA-256, role and companion identity map. Add `tag`, `tag_commit` and `title_evidence_sha256` when applicable. |
| `acceptance` | Positive integer `minimum_net_gain`, maximum paired task regressions in `max_task_regressions`, and `require_frozen_safety` set to true. |

| Field | Content |
| --- | --- |
| `checkpoints` | Eligible checkpoint IDs with model, family and contrast. Use the same immutable revision across both paths. |
| `checkpoints.*.paths` | `local_p` and `fallback`. Give each the [panel controls](release-comparison.md), `missing_controls: []`, calibration identity with `source` and `external`, and the two preregistered `claim_locks`. |

Save the lock digest outside the collection. Choose the eligible roster and
minimum net gain before reviewing any results. Use a new lock when the
artifacts, models, endpoints or comparison conditions change.

```sh
python3 lab/adjacent_band_comparison.py lock PLAN \
  --smaller-zip SMALL_ZIP --larger-zip LARGE_ZIP
```

## Collect and replay

Supply schema 1 observations with the plan digest in `plan_sha256`.
Under `checkpoints.ID.PATH.arms`, record `stock`, `roundtrip`,
`smaller` and `larger` using the existing release comparison arm records.
Runnable arms also carry `evaluation_inputs_sha256` for the ordered
generation inputs and `generation_sha256` for the ordered generation
outputs. Use full checkpoint identity in `output_sha256`. Use the same
canonical hashing procedure for all paired arm identities. Do not compare
results from different observation procedures.

For edited arms, include `fitting_corpus` with the locked digest and byte
size. For each runnable fallback arm include the `fallback_inputs`
record from [capture and replay](fallback-inputs.md). Include measured
bake and evaluation times and peak RSS when available. Record load,
resource and behavioral failures explicitly and retain their measurements.

Under `claims.PATH.ARM.LOCK`, include the claim registry `inventory`,
`plan` and `results` documents. Set each applicable claim observation's
`checkpoint_sha256` to the edited run checkpoint identity. The ledger
revalidates the claim lock and requires a matching artifact, revision,
configuration and edited checkpoint. Missing claims remain untested.

Optionally supply `checkpoints.ID.PATH.paired` with the matching
`controls_sha256`, `smaller_sha256` and `larger_sha256`, plus the
existing paired utility `task_report` and frozen safety `assessment`
when available. The ledger retains task-level gains and losses, the paired
safety report and the intervals in individual claim runs. Keep original
reports and any private observations outside Git.

```sh
python3 lab/adjacent_band_comparison.py replay PLAN OBSERVATIONS REPORT \
  --expected-plan-sha256 PLAN_SHA256 \
  --smaller-zip SMALL_ZIP --larger-zip LARGE_ZIP
```

A checkpoint qualifies only when both paths pass stock round-trip controls
and each required claim predicate. The ledger records path and checkpoint
transitions, keeping lost, unchanged, incompatible and unresolved cells
visible. A failed load needs a confirmed compatibility result before it
counts as a coverage loss or creates a win for the other arm. An improvement on an already qualified checkpoint appears under
its paired utility tasks. Confirmed new checkpoints and net change are
reported per added ZIP byte. Net change per added delivered byte is available
when delivered size increases.

Unresolved classifications widen the identification bounds on net qualified
checkpoints. These are best and worst outcomes over the frozen roster, with
no sampling interpretation. The claim reports carry their own intervals
and sample limitations. Reject an incremental claim if the upper net bound
is below the frozen minimum or if a required preservation gate fails.
The ledger supplies evidence for review. Title assignment and release
promotion remain owner decisions.

The original matched pilot has generation measurements on one benign
checkpoint. The Gemma challenger has exploratory recovery measurements.
Neither record fills the independent claim and preservation cells required
by this ledger. Use the synthetic tests to exercise the ledger while the
new panel's evidence is pending.
