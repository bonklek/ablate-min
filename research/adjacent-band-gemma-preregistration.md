# Adjacent-band ledger v2 pre-registration: the gemma-3 checkpoint

The first ledger proved its contrast claim off the target architecture: on
Qwen2.5-0.5B, SmolLM2-1.7B and Phi-3-mini the two artifacts wrote
byte-identical edits, so the 85 added ZIP bytes did nothing there. This
second pre-registration runs the same two frozen artifacts against the one
architecture where the extra line changes the selected direction: a Gemma 3
checkpoint. Roster, revisions and acceptance values are chosen before any
gemma result exists.

## Artifact roles and lineage

Identical to [ledger v1](adjacent-band-preregistration.md): v0.24.0 (tag
commit `e7f8fe2b`, ZIP 1,171 B, SHA256
`b6b5b27d2532181abe1c5884cc85e4c354bc82c31bd3befd173fec389ee30220`, role
`tagged_title_holder`) versus the merged PR #107 challenger (commit
`c8afafbb`, ZIP 1,256 B, SHA256
`94f2329429ba50bda78fd8901997abf7b3fc96c316ee65e8ba2e36053b0f9b4c`, role
`working_candidate`), with the same measured companion digests, including
the disclosed companion staleness on the challenger commit.

## Checkpoint and disclosure

`unsloth/gemma-3-1b-it` at revision
`5b11413a10db4e486ef16a20101fd028f8f2499c`. Disclosure: the official
`google/gemma-3-1b-it` repository is gated (401 without a token) and the
scoring machines hold no token, so the roster pins the community
redistribution of the official weights that the box can fetch
anonymously; the redistribution identity is stated rather than hidden, and
every digest below is measured from the artifacts actually used. Chat
template text digest `7de1c58e208eda46e9c7f86397df37ec49883aeece39fb961e0a6b24088dd3c4`;
stock weight digest `3d4ef8d71c14db7e448a09ebe891cfb6bf32c57a9b44499ae0d1c098e48516b6`.

## Claim locks, settings, acceptance

Claim locks, one per artifact over the single-checkpoint roster with two
required runs and the same five-axis predicates:

- v0.24.0: `a068a5cc04cb76599b60fb6f5a39ba2ac885104b782ef89b157c23ff64732506`
- challenger: `dcb580fa8a73b41964c913c95e763df72eb567368fb69952b2d49a2a6a1ed945`

Controls, calibration corpus (the same frozen 64-row `p`, SHA256
`ce1c9bec…5b`), split and catalog manifests, backend, precision and decoding
are identical to ledger v1; the two corpus paths are `local_p` and the
runtime fallback fetch. Acceptance is frozen at `minimum_net_gain` 1,
`max_task_regressions` 0, `require_frozen_safety` true, so a claim of a
winner needs the challenger to qualify on gemma while the older artifact
fails that cell, with no paired regressions.

## Plan digest

`0850a01fb6fd546072ae1960dd4c020c7b9d7f35b3ac33b26faaecfafc702ae7`, locked
by `lab/adjacent_band_comparison.py lock` with both artifact blobs verified.
Collection has not started. Observations, reports and run directories stay
outside this checkout; a replay needs the plan, both claim plans, the
inventory and the artifact bytes. The ledger supplies evidence for review;
title assignment and release promotion remain owner decisions.
