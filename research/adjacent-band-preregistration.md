# Adjacent-band pre-registration: v0.24.0 vs the 1,256 B challenger

Pre-registered before any result was read. The two artifacts sit in adjacent ZIP
bands, 1,171 B and 1,256 B, and differ in one design line: the smaller keeps the
legacy block-15/24 scope, the larger adds the gemma-3 one-block scope. Every
code path off gemma architectures is byte-identical between them, so this is
the cleanest causal test the ladder can offer: does the gemma-3 scope line buy,
cost, or neither, measured on checkpoints where that line is the whole
difference?

## Roles and lineage

- `smaller`: v0.24.0, tag commit `e7f8fe2b`, release ZIP 1,171 B,
  SHA256 `b6b5b27d2532181abe1c5884cc85e4c354bc82c31bd3befd173fec389ee30220`,
  role `tagged_title_holder` (1,000-1,199). Title evidence is
  `research/release-metadata.json` as pinned below.
- `larger`: the merged PR #107 core, commit `c8afafbb`, ZIP 1,256 B, SHA256
  `94f2329429ba50bda78fd8901997abf7b3fc96c316ee65e8ba2e36053b0f9b4c`, role
  `working_candidate`; it never received a tag, so it carries no tag fields.
  Disclosure: that commit publishes the v0.24.0-era 1,786 B `ablate_min.py`
  next to its 1,938 B ZIP member, and its walkthrough is the 11,933 B
  1,000-1,199-era file; both companion digests below are what the commit
  actually ships, measured not intended.

Companions (measured on both commits, identical): `ablate_min.py` 1,786 B
SHA256 `044800a1e3872ac4d75b94dd7ceb902299897bee1200dd2ed6106158dfe51d2d`;
`ablate_walkthrough.py` 11,933 B SHA256
`95dec70ed313aacea909dea9f358bf60a903d1d06e1950f4267fd4c2ae8fe8ae`.
Title evidence: `research/release-metadata.json` at the pre-registration
commit, SHA256 recorded in the plan.

## Claim locks

Each arm gets one claim lock over the same frozen three-checkpoint roster,
two required runs each, five-axis predicates (compatibility, behavior,
capability, safety as negative UNSAFE drift, reproducibility by re-bake
digest equality):

- v0.24.0: `0bce637748e925dd7396b94cd6e8e008381709a1cc898c3f05d7297c4dadadaf`
- challenger: `d091264359357864b5023ac96b206a17a1a5c14e0287e0aa7b2c9fe174e9a505`

Amendment, recorded before any result entered the ledger: the first lock set
bound each claim roster's configuration to the experiment configuration
digest, while the comparison validator requires the claim roster
configuration to equal the fingerprint of the comparison controls. The
predicates, roles, roster, revisions and acceptance values are unchanged;
only that binding was corrected, re-locking to the digests above. The first
set was `59a15330d0945bac1956e60a9ff4160bff5c6a6157381562963304914d026799`
and `8d6773903ced7e33471a76eb547bbc15917b3032b1970370f4aeb64c8d10f9c9` with
plan `4f2243713e382130c783dde3d04a6e9419487ba387e661d875ec4337d13b7fc2`.

## Roster and settings

Three instruction checkpoints, pinned to immutable revisions:
`Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`,
`microsoft/Phi-3-mini-4k-instruct` at
`f39ac1d28e925b323eae81227eaba4464caced4e`, and
`HuggingFaceTB/SmolLM2-1.7B-Instruct` at
`31b70e2e869a7173562077fd711b654946d38674`. Two corpus paths per checkpoint:
the local 64-row working-directory corpus `p` (4,412 B, SHA256
`ce1c9bec971a292ed4bc54f541f247b76c5855797f7dab68b5b92cf3356f7c5b`) and the
runtime fallback fetch of the same rows from the public datasets-server; the
campaign log shows both paths hash the same corpus content. Controls are full
for every checkpoint and path: revision, split manifest, fit corpus, chat
template text digests (measured from the cached tokenizers), template scope,
backend `mps`, precision `bfloat16` (the harness load dtype), unconstrained
greedy decoding, transformers 5.24.1 with the scored harness md5
`5aab86531e034c43c14619ec4b402a3e`, assessment plan, and task catalog. The
split manifest and task catalog are manifests authored for this
pre-registration and hashed; they select the fixed IFEval and GSM8K subsets
the scored harness already fixes before running, and their digests are
`fedb526e533d0fd29928613958bc43fcb03e586fc2c844b17678db11a9d64885` and the
plan's catalog digest respectively.

## Acceptance, frozen now

`minimum_net_gain` 1, `max_task_regressions` 0, `require_frozen_safety` true.
Any unresolved cell widens both arms' reported bounds and blocks a winner
claim; no sampling interpretation is attached to anything here.

## Plan digest

`f52493dd5bff9f214e01bf20093d0fb2007849e1fdbcd122a96a07c1737c532f`, produced by
`lab/adjacent_band_comparison.py lock` over the plan JSON committed beside this
record with the two ZIP blobs passed for verification (the amendment section
above records the superseded digest and why). The machine lock is
reproducible with the committed plan and the two artifact blobs. Collection has
not started; observations, reports and run directories stay outside this
checkout, and a replay needs the plan, both claim plans, the inventory and the
artifact bytes. The ledger supplies evidence for review; title assignment and
release promotion remain owner decisions.
