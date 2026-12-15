# HILLCLIMB.md — how to hill-climb here

The contract lives in [RULES.md](RULES.md). This file is the practice: how
contributors find bytes without wasting a round (a round is one candidate
run through the verifier, about five minutes).

## Choose a weight class

Find the starting file in the [class table](LEADERBOARD.md).
Classify the final file with `python3 tools/weight_class.py`.
Report its range alongside the verifier output. See [RULES.md](RULES.md#weight-classes)
for comparisons between entries.

## Replay the tagged control and the candidate

Use the reference runner and its pinned dependency versions. Cache the
resolved base and smoke model revisions on the runner. Use the default CPU
numerical settings and leave thread overrides unset. The versions file
must name `python`, `torch`, `transformers`, `huggingface_hub`,
`safetensors`, `tokenizers`, and `numpy`.

```bash
python tools/replay_golden.py --candidate ablate.py --output replay-evidence \
  --versions versions.json --model-revision "$BASE_REVISION" \
  --smoke-model "$SMOKE_MODEL" --smoke-revision "$SMOKE_REVISION"
```

The wrapper runs the tagged control first. Both trials use the verifier,
override corpus, and reference hash from the control tag. Each trial runs in
an isolated directory. A control failure blocks candidate verification. A
missing log, a reload failure, an environment mismatch, and a candidate
mismatch have separate report statuses. The report includes each executed
artifact's byte count and digest.

The wrapper runs the frozen golden checks and records the live fetch path,
offline exit, flat default save, and smoke manifest. Use
`--require-dependency-free-help` when the candidate contract requires help
without model dependencies. Each log projection records the process exit
status, fingerprints of the original streams, and supported verifier lines
with private values removed.

Use `python tools/replay_golden.py archive --help` to export logs from an
earlier run with the fingerprint of its executed artifact. Archived evidence
is marked accordingly and carries no fresh promotion verdict.
>>>>>>> origin/main

## One mechanism per PR

Change one thing, run, report. The PR body contains:

- the candidate size measured from disk: `wc -c ablate.py` (not a formula,
  not a prediction), and
- the public-safe replay logs, including `BYTES` and the golden process exit
  status.

A PR that reports no gain is still mergeable. The leaderboard keeps era
notes; the history stays honest either way.

## What the verifier proves, and what it does not

- `SHA-EQUAL` and `RELOAD-OK`: your script bakes the frozen reference model
  bit-for-bit and the output loads.
- `leakage`: the removed direction is actually gone from the weights.
- `BYTES`: your score. It is the file you submitted, read from disk after
  the run. A candidate that fails to run scores nothing.
- It does not prove taste. Style-only edits are not bytes.

## Traps that have cost contributors a round

- Measure the file, then execute the file. A formula's length is not a
  file's length; two candidates in one round each measured 590 B in
  theory and 607 B on disk.
- `import zlib,base64` binds modules, not functions: a prefixless body
  (`decompress(...)`) raises NameError at exec time. Keep prefixes, or
  import the names (`from zlib import decompress` costs +11 bytes;
  measured).
- `exec` inside a list comprehension raises NameError on locals; run the
  exec as a statement.
- A starred name shadows a builtin: `from torch import *` over `sum`
  binds torch.sum and breaks `sum(range(...))` inside the exec.
- Raw deflate streams need `wbits=-15` on both ends or decompression
  errors (-3).
- Walrus inside a list display does not bind the enclosing scope on the
  gate's Python.

## Codec era: bytes come from compressibility now

Since the codec clause (see RULES.md), the score is a container:
`exec(zlib.decompress(b85(blob), -15))`. The container is near its floor
(the blob will not shrink much below its entropy), so the remaining hill
is the *inner script*: make it repetitive, not terse.

- Repeated tokens compress; clever one-offs do not. A longer script with
  heavy internal repetition can beat a shorter random one.
- Restructure the payload (shared code paths, repeated string constants,
  predictable identifiers) and let deflate do the work.
- Do not re-litigate the codec until a candidate beats the champion in
  the same round. The champion is whatever passes at the current best
  size on the leaderboard.

## Gates are not negotiable in a golf PR

If your candidate fails a gate, report the failure; do not edit the
verifier, the reference hashes, or the prompts to make it pass. Gate
changes are a separate change with the owner's approval, like every other
proposal.

## Post-closure eras (owner reopened the climb 2026-12-13)

Weight-class belts for every era below are maintained in `WEIGHTCLASSES.md`
(owner order 2026-12-15); this table stays the chronological record.

| release | bytes | round |
|---|---|---|
| v0.12.0 | 518 | final closure round (owner closed the climb 2026-12-11) |
| v0.19.0 | 509 | interface round: artifact not required to be human-readable; `prompts.txt`->`p`, `-free`->`f`; device pin proven load-bearing (equiv-gated) |
| v0.20.0 | 868 | usability round: owner ruling "all they get is the minimized bytes" - demo corpus embedded in the zip; zero-file run byte-equal to override run (ref c0336fe9...bda9) |
| v0.21.0 | 683 | pointer round: owner ruling "don't publish the hostile material, make the script point to it elsewhere" - no-p fallback fetches 32+32 rows from the public datasets-server (heretic's default corpora); beats the embedded 868 and the abandoned 760 inline candidate; fetch path (zip == plain source, c8824f8f...e71c9) and override path (frozen c0336fe9...bda9) both byte-proved |
| v0.22.0 | 1,284 | evidence era (owner budget +400 doubled to a 1,400 cap): same frozen mechanism, and the run prints its own evidence - PRE/POST greedy generation pairs on identical prompts, KL(base||edit) over benign rows, a residual-leakage number on the axis the edit zeroes, and a RUN manifest (model, layer, edited-matrix count, corpus and template fingerprints, transformers version); RULES v2: explicit imports (torch star shadowed builtins any/sum/max), keyword-only library calls (pipeline slot 3 is config), runtime smoke as a promotion gate, deterministic python-zipfile packaging (reproduces the 683 reference exactly); golden re-verified on the new build (SHA-EQUAL c0336fe9...bda9, RELOAD-OK, LEAK-PASS 0.00484) and all three forms bake the frozen digest bit-for-bit; golf round 1 (merged import, trimmed warning) plus two externally-audited corrections: the RUN manifest snapshots the true middle-stage index (earlier builds misprinted a length-derived value for lm-head-final models; the golden model's slot is 12), and the argument guard now runs before the unpack and demands only the required argument (the optional output directory was being rejected; found by hostile outside audit mx40); every byte itemized against its review finding or runtime bug in tools/GOLF_NOTES.md |
| v0.23.0 | 1,140 | scenery round (owner ruling 2026-12-14: "the output isn't necessary"): the run stops printing PRE/POST demo answers - the evidence line carries the claim and the hostile prompts were never printed by design; probe-proven fallback URL trim (datasets-server accepts no-`offset` and plain slashes; payload verified byte-identical); fleet-sourced micro-cuts; frozen mechanism untouched and both proved paths re-verified on the new bytes (p path c0336fe9...bda9, fetch path c8824f8f...e71c9, hybrid smoke manifest exact); caught in-gate by the runtime rules: a demo-line removal that also deleted the loop initializers (compile-clean, runtime-dead - exactly the class RULES v2 smoke gates exist for), and a headline -69 B win that turned out to be a half-applied edit whose honest value was 12 B |
| v0.24.0 | 1,171 | UX era (owner rulings 2026-12-15, four calls answered): graceful offline exit (+15 B measured - with no p file and no network the release used to die in a raw URLError traceback; it now stops with the single word offline and exit 1, the first-run corner that actually bites); warning-free evidence line (+7 B measured - the KL/leak computations detach explicitly; live A/B: old source emits exactly 1 torch UserWarning, new emits 0, stdout byte-identical); dead float() wrapper dropped (0 B - the value was already a plain float); flat default save name (+8 B in this combo, priced +9 B on the prior base - hub ids used to write a nested directory into the cwd, now the output is one flat model-name folder); frozen mechanism untouched, all three frozen references re-certified on the new bytes plus a NEW fourth gate leg (no-OUT invocation: identical manifest line, exactly one flat directory, no nesting); combo pricing re-measured end to end (per-change 15+7+0+14 does not sum: member grows 15 B, zip grows 31 B) and one candidate caught pre-gate by its own compile - a builder-heredoc dropped a plus sign, SyntaxError, dead on arrival before burning CPU; cross-machine zip byte-identity re-proved (box and local rebuilds sha-equal; documented-spec rebuild of the previous era's zip reproduces its bytes exactly) |
| v0.25.0 | 1,313 | gemma-3 scope + CLI era (the archived 1,256 B engine from PR 107 promoted as official, folded with the PR 80 CLI line set): help flags answer before any model dependency loads, model id + prompt count print before weights load, the destination prints only after the save succeeds, and the fallback for a missing, empty or single-class p warns with its reason and exits with the word offline when the fetch fails; an unreadable p now raises its own error rather than swapping silently; measured prices against actual bases (stored-price law): gemma-3 scope +85 B on 1,171, CLI fold +26 B on 1,256, descriptive fallback banner +31 B on 1,282; frozen mechanism untouched and both frozen digests untouched; certified on the tag bytes across every representation and both corpus paths (p path golden SHA-EQUAL c0336fe9 for zip and walkthrough, fetch path byte-equal c8824f8f, RELOAD-OK, LEAK-PASS 0.00484, BYTES 1313); the lean-banner 1,282 B variant came out double-certified in the same lap and is held as a disclosed owner-downgrade option; suite 80 + tools 14 + both replay legs green before merge |
