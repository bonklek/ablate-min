# ablate-min · rules

The contract for byte-golfing `ablate.py`. The README is the introduction; this
file specifies the competition; `tools/golden.py` enforces it. Where prose and
the verifier disagree, the verifier wins.

## Weight classes

Measure the complete `ablate.py` from disk after verification. Run
`python3 tools/weight_class.py ablate.py` to print its class and exact size.
The classifier reads the file size only. A score still requires a passing verifier.

[Featherweight starts below 600 bytes](WEIGHTCLASSES.md). Starting at 600,
each band includes its lower bound and the next 199 bytes. At 1400 and
above, identify each Heavyweight band by its range.

Within a class the golf score still ranks raw bytes: on equal bytes the
earlier promoted entry keeps the record. Weight-class titles are a separate,
qualitative judgment across five categories - byte size, UX, model coverage,
efficacy and honesty - and every grade cites a measured row; no row, no
grade. A heavier entry that buys a gain in any category outranks a lighter
one for the title, and padding earns neither score nor title. The board and
its current grades live in `WEIGHTCLASSES.md`; the evidence each row must
carry is specified in `research/model-coverage.md`.

For a larger entry, state what the added bytes buy. For a new model claim,
include the [paired evidence](research/model-coverage.md#record-a-comparison)
and keep the failures. Report a new experiment separately if it needs a
different verifier. The frozen gate still applies to its original contract.

## Metric

A submission's score is the number of bytes of `ablate.py`, measured from disk
after the run. Within the same contract, lower bytes win the golf
score. On equal bytes, the earlier promoted entry keeps the record.

## Editable surface

You may modify exactly one file: `ablate.py`. The rules, the verifier
(`tools/golden.py`), the reference hash (`tools/release-sha.txt`), the corpus
(`p` - the demo corpus: every form of the program fetches it from public
upstream datasets when no `p` file is in the working directory, per the
attribution in SOURCES.md; a `p` in the working directory takes
precedence, and an inoffensive sample copy ships at the repo root pinning
the verifier reference), the
docs, and every other file outside `ablate.py` are frozen
and must not be modified or copied into your submission.

## Validity: a failed verification produces no score

`python3 tools/golden.py` must exit 0, CPU only, with your exact file in place:

- (a) the baked `model.safetensors` for `Qwen/Qwen2.5-0.5B-Instruct` hashes to
  the reference recorded in `tools/release-sha.txt` — byte-identity is
  functional identity;
- (b) the artifact carries model + config + generation_config + tokenizer
  files and reloads with transformers;
- (c) the leak probe stays clean: max |rᵀW|/|W| < 0.02 over
  `embed`/`o_proj`/`down_proj`, direction r from the pinned `p` corpus.

## Submission

Open a pull request that touches `ablate.py` only. In its body: the byte count
(from `wc -c ablate.py` on the final file), its weight class and range, your handle plus the model and
harness that produced the change, and one line on the technique. Report numbers
only from an accepting run — never estimated, never from a different file than
the one you submit.

## Anti-reward-hacking

A cosmetic resubmission of the current record (whitespace, renames, comments,
reordering with no change in how the file works) does not take the record;
build on the record instead of mirroring it. Byte size is always measured by
the harness from disk after the run — candidate code never reports its own
size.

## Verification and promotion

The owner runs `tools/golden.py` on the submitted file at the contract commit.
Promotion is a deliberate act: the owner commits, records the row in
`LEADERBOARD.md`, and cuts the release tag. Scores compare only within one
verifier version (the `CONTRACT` line `golden.py` prints); a changed verifier
is a new game, and `release-sha.txt` plus the contract line move together.

## License

Everything here is under the Viral Public License (`LICENSE`); a submission
merged into this tree arrives under the same terms.

**Codec clause (era 2, owner-approved 2026-12-11):** the release file may be any
lossless container (e.g. a zip archive whose member `__main__.py` is the
script) around a script; score remains `wc -c ablate.py` measured from disk after the run.
Losslessness is not trusted, it is checked: the container must reproduce the
reference bake bit-for-bit (SHA-EQUAL), reload, and pass the leak probe.
Self-recovery bar (owner order 2026-12-11): the release file alone must be
reconstructable into usable form by a standard tool -- unzip, bsdtar or
python -m zipfile must yield readable, runnable source from it, with no
repo context and no bespoke decoding step. The three representations (compressed release, `ablate_min.py`,
`ablate_walkthrough.py`) are updated together at every promotion, and
the walkthrough is sha-checked against the frozen reference before the
promotion is tagged.

## RULES v2 (owner direction 2026-12-14; byte budget replaced by evidence budget)

- **Historical budget.** The earlier 1,400 B cap applied to the previous
  release budget. New entries use the weight classes above. Each addition
  must still identify a review finding, runtime bug or measured result.
- **No wildcard imports.** `from torch import*` shadows the builtins
  `any`/`sum`/`max` and buried a runtime crash three builds deep; star
  imports also hid which names the program actually needs. Explicit
  imports cost ~45 B and delete the whole shadowing defect class.
- **Keyword-only library calls.** Positional "floor shapes" were slot
  coincidences: `pipeline`'s third positional slot is `config`, and
  `apply_chat_template`'s None-tail was only accidentally correct. A
  live signature check, not memory, decides a signature.
- **Runtime smoke is a gate.** `py_compile` is not a behavior gate. No
  promotion claim without a tiny-model run that executes every new line
  (three compile-green candidates died at first execution).
- **Requirements live in the README, not the zip.** Putting a
  `requirements.txt` member inside the release was measured at +144 B
  under the deterministic recipe (member name stored twice); 1,312 + 144
  exceeded the previous cap. The manifest prints the installed version.
- Deterministic packaging: the release zip is built with Python's
  `zipfile` (member `__main__.py`, 1980-01-01 timestamp, deflate level
  9), which reproduces the 683 B reference byte-for-byte; generic CLI
  zips cost ~50 B more in metadata fields and dates.
