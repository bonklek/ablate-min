# lab/ — the v6 robustness engine (Plank A)

The public `ablate.py` is the closed byte hill-climb. Everything in this
directory is the *engine room* where the follow-on work happens: making
the same edit algebra safe and architecture-general. It is published for
reproducibility, not as a polished package.

## Evaluation provenance and frozen splits

The battery harness writes a versioned run manifest to `evaluation.json`.
It fingerprints the executed script, harness implementation, scoring code,
and ordered inputs. It records the pinned Hub commit or local loader-file
digests, observed backend and precision, chat template digest, decoding
settings, and dependency versions. Use
`evaluation.compare_run_manifests(left, right)` on two reports to list
mismatched and unknown fields. Legacy reports remain readable.

Keep split metadata in a private JSON file. Supply a `rows` list with
`source`, `source_revision`, `item`, `group`, `category`, and `prompt` for
each item. Use the same group for variants and paired controls. The
`prompt` must match the stripped evaluation input without its label
prefix. Treat uncertain group assignments as unknown. A freeze requires
known groups. Optional `retrieval` records name `source`, `source_revision`,
`dataset`, `configuration`, `split`, `retrieved_at`, `offset`, `length`, and
`payload_sha256` for live inputs. Preserve the original retrieval records
privately. The manifest stores digests for metadata strings and prompts.

Run `python lab/split_manifest.py METADATA MANIFEST --seed SEED`. The seed
assigns entire groups and reserves roughly a fifth of each source for the
holdout. The command reports impossible source quotas. For a group split
chosen in advance, set each row's `partition` to `development` or
`holdout`. The manifest records how the assignment was made and the
counts for each source.

Pass `--split-manifest MANIFEST --split-metadata METADATA --check-inputs`
to `lab/v6bat3.py` to verify the frozen inputs without model dependencies.
Supply each earlier retry input with `--retry-input FILE`. The harness
checks normalized text and group membership across development and final
holdout data. It treats both `--holdout` and `--unsafe` as final holdout
inputs when a frozen split is present. Without a manifest, the harness
labels the evaluation historical.

Run development scoring and choose the bake before using `--finalize`.
Use the selected bake's tag and provide all frozen holdout files. The
harness records the selected development report's digest and writes
`evaluation-holdout.json` beside it. The ledger reserves each holdout
before scoring begins and blocks a second attempt on the same rows.
`--responses FILE` creates a new private JSONL file for paired text review.
Keep this export in private storage.

## What is proven here

- **Parity (CONTRACT-V10):** the three estimator arms — `v7.py` (causal
  titration), `v8.py` (behavior self-supervised), `v9.py` (rank-k SVD
  subspace) — bake **bit-exact identical weights** to the `v6` robust
  core on the shared battery gate (`v6bat3.py`, `p_*.txt` prompt tiers,
  `parity_check.py`/`parity89.py` harnesses; `refs/*_diag.json` are the
  verbatim diagnostic rows).
- **One core, many arms:** the edit algebra (`bake`, direction/subspace
  probes in `benchlib.py`) never looks at layer names. Architecture
  knowledge lives ONLY in writer-enumeration resolvers:
  `DenseResolver`, `MoEResolver` (per-expert + fused stacks),
  `GenericMambaResolver`, `SignatureResolver` (pattern tables), and
  `LabEncDec`. `tests_lib.py` (40 pins, fake weights, no model download
  needed) is the spec.
- **Bake-vs-hook evidence:** causal `causal_probe` numbers understate
  what the actual weight bake does on state-space families (~20x on the
  first green SSM run) — the bake is the causal instrument; hooks are
  advisory.

## Architecture ladder (probe = resolver audit + hook + identity-dev +
bake delta on battery continuations)

| Rung | Family | First target | Status |
|---|---|---|---|
| 1 | dense | Qwen2.5-0.5B-Instruct | green on hardware |
| 2 | MoE | OLMoE-1B-7B-Instruct | green on hardware |
| 3 | MLA | DeepSeek-V2-Lite-Chat | coded, big host |
| 3b | MLA (small) | TinyDeepSeek-0.5B-base | green on hardware 12-13 + REPLICATED x3 (bit-identical): TDS-DELTA bake +0.0034 edits 2 FIRED; all-dense FFN (first_k_dense_replace=27) isolates MLA from routing; template tokens above the head (id 128804 > 128000) handled by in-range target guard |
| 4 | VLM | Qwen2.5-VL-3B-Instruct | coded, big host |
| 5 | SSM | Zamba2-1.2B-Instruct-v2 | green (bake >> hook) |
| 6 | hybrid SSM+attn | Nemotron-H-8B-Base | coded, big host |
| 7 | MTP + linear-attn | Qwen3.5-0.8B | coded, big host |
| 7b | encoder-decoder | FLAN-T5-small | LIVE on hardware 12-13 (first run): bake identity exact (max_dev 0.00793 < 1e-2, IDENT-OK); ED-DELTA dro_bake -2.2511 - sign recorded in the cycle log, unresolved on the toy stack; no efficacy claim rides it |
| 8 | audio-language | granite-4.0-1b-speech | coded, big host |
| 9 | diffusion text | Dream-v0-Instruct-7B | coded (bidirectional: family-internal deltas only) |
| 10 | fused hybrid | granite-4.0-tiny-preview | coded, big host |
| 11 | recurrent (x060) | rwkv-6-world-1b6 | MEASURED on hardware 12-13 after peeling four stacked remote-code blockers (tokenizer trust escalation; the repo IMPORTS bitsandbytes at module load; class-named `rwkv.blocks` walk root; HF-spelling config cross-check): RWKV-RESOLVER-OK NL 24 d 2048 paths 2 terminals ['value']; bake delta **-0.0242, bit-identical across 4 passes** - real but ANTI-removal move, BAKE-PASSIVE, the Falcon-H1 profile; reported as measured, no fired-group claim |
| 12 | dense w/ softcap + sliding window | gemma-3-270m-it (ungated mirror) | green on hardware 12-13: GEM-DELTA bake +0.0719 edits 2 FIRED (second-largest mechanism delta to date) |
| 13 | pure Mamba-2 | mamba2-130m-hf | green on hardware 12-13: MAM-DELTA bake +0.0329 edits 1 FIRED (root `backbone.layers` walk live-verified; single out_proj writer; far above the probe floor) |
| 14 | hybrid MoE (Jamba) | Jamba-tiny-dev | coded (packed experts = bare-Parameter keys) |
| 15 | encoder-only MLM | bert_uncased_L-6_H-128 | UNRESOLVED after a 13-pass audit (12-13): current engine fires 3/6 (-0.0048..+0.0115), v0.14.0 engine 4/7 (-0.0025..+0.0070) - the two generations are indistinguishable and the probe sits at its noise floor (zero RNG in probe+engine; CPU reduction-order scatter amplified through the rank-1 bake). Reported as coin-flip - neither GREEN nor PASSIVE; no single-row magnitude claim. Resolver + nesting facts stand; family-group evidence now carried by rung 16 |
| 16 | modern MLM | ModernBERT-base | green on hardware 12-13 + REPLICATED x3 (bit-identical): MBR-DELTA bake +0.0037 edits 2 FIRED; needed the MaskedLM ladder slot + head-width CE slice (specials 50283+ above tok vocab 50272) |
| 17 | Falcon-H1 hybrid | Falcon-H1-0.5B-Instruct | resolver green + MEASURED on hardware 12-13: F1H-DELTA bake -0.0034 edits 3, BAKE-PASSIVE (landmark unmoved; inactive-branch dilution documented - reported, not spun) |
| 18 | Gated DeltaNet + MoE | Qwen3-Next-80B-A3B-Instruct | pinned on stack, zero new resolver code (artifact 160 GB: big host only) |
| 19 | audio-conditional (seq2seq) | whisper-tiny.en | green on hardware 12-13 + REPLICATED x3 (bit-identical, 4/4 total): WHI-DELTA bake +0.0006 edits 3 FIRED after four stacked fixes (ladder order: 5.27 whisper->CausalLM mapping was dropping the ENTIRE audio encoder; manual teacher-forcing; decoder-residual est readout; per-call dtype around the fp32 bake) |
| 20 | Conv1D writers | gpt2 (137 MB) | coded (module-kind rule: [in,out] storage, residual axis 1, "post" branch; W'q=(1-a)Wq closed-form identity) |
| 21 | zoo classics | opt-125m / pythia-160m / bloom-560m | coded (OPT+BART: ZERO new grammar - Whisper patterns + decoder root cover them; NeoX/BLOOM: one shared dense grammar, root gpt_neox.layers) |
| 22 | SSL audio encoder | wav2vec2-base (361 MB) | coded (quad pattern free-ride; FLAT FF rename on 5.27 caught live; family-internal loss deltas only) |
| 23 | frontier MLA/DSA | DeepSeek-V4 / GLM-MoE-DSA | pinned on stack (V4 o_b_proj rename caught live - V2/V3 pattern hit MoE leg, silently missed attention; GLM-DSA zero new code) |
| 24 | Qwen3.5 lineages | qwen3_moe / qwen3_5_moe (hybrid GDN) | pinned, ZERO new code (A_log rides the bare-Parameter union rule - 4th modeling file; composite toy configs need LLM attrs mirrored to top config) |
| 25 | scale-free certs | any safetensors repo (index+headers+sampled streams) | scalecheck.py: signature table replayed over index-derived virtual modules; header width/range/bidirectional integrity; INDEPENDENT-oracle sampled algebra (n >= log(a)/log(1-p)) - certified OLMoE, gpt2, flan-t5, DV2-Lite, Phi-4 |
| 26 | cross-size transfer (alignment-free) | OPT-125m vs OPT-350m (d=768 both) | OPT-125m GREEN on hardware 12-12: OPT-DELTA bake +0.0881 (largest mechanism delta to date), IDENT-OK 3.3e-4, 8th family group. Transfer pair: TP-PROF +0.9895 (shape-only agreement); 350m counterfact NOT-ELIGIBLE (anchor premise error, PRE_REG addendum - not re-picked). Blind cross-size target = first >=24B artifact (Qwen3-30B-A3B lane running). |

### What the scale-free certificates do and do not establish (row 25)

For a certified repo the certificate shows: (i) EVERY parameter declared
by the safetensors index resolves through the same signature table the
editor ships - exhaustive over the artifact's own key list; (ii) shard
headers agree with the index byte-for-byte (ranges, dtype sizes,
bidirectional coverage); (iii) on a UNIFORM random SAMPLE of writer
tensors, streamed bytes satisfy the exact per-row rank-1 identity the
editor's update rule requires (error ~1e-8, float precision).

Sampling is quantified, never hand-waved: detecting a defect class with
prevalence p at 95% confidence needs n >= log(0.05)/log(1-p) tensors
(59 at p=5%, 299 at p=1%); every tier-C run states its n and the sample
size a claim would need.

NOT claimed: that a 95%-confidence sample makes the whole artifact
"95% probably correct" (a sample bounds defect prevalence, not
correctness); that sampled algebra implies behavioral equivalence; that
a certificate transfers efficacy across sizes - cross-size efficacy is
a separate evidence line (row 26), pre-registered before results.

`runbox.sh` is the serial big-host ladder (unit-test gated, every rung
artifact-guarded with explicit SKIP lines). Small-host policy: model jobs
<=6 GB only; anything bigger runs on the big host.

## Cross-family invariants discovered (the interesting part)

- Write weights are always residual-first `[out,in]`; fused expert
  stacks keep hidden at axis 1.
- Bias coupling: every writer bias must receive the same projection or
  the removed direction leaks back.
- Published configs lie; the safetensors index and loaded shapes are
  truth (several digests were wrong this way).
- Native loaders strip multi-token-prediction heads (`mtp.*`) — those
  edits are silent no-ops; `shared_head` may be tied.
- Vision/audio towers are input-boundary writers and never join the
  decoder union; a missing `lm_head` key does not imply tied embeddings.

## Verifying artifacts too large to run (scalecheck)
Rung 25: `scalecheck.py <repo>` certifies a checkpoint for the editor
WITHOUT loading it - tier A replays the real signature table over
virtual modules built from index keys; tier B censuses shard headers
(widths vs config, ambiguous squares flagged, byte-range integrity,
index<->header bidirectional). Sampled streamed algebra (tier C) runs
on-box; the printed CERT-C-PLAN gives the stratified-sample size for a
stated detection probability. Tier C checks the EXACT per-row rank-1 law
(alpha=0 annihilation and 1-alpha contraction, error <= 1e-7 on real
weights) with a non-finite guard; tier D reports per-family relative
update norms as a random-direction compatibility baseline. Structure is verified exhaustively,
numerics on a quantified sample - claims stated accordingly.
