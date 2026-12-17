# Weight classes

The hill-climb is organized like boxing. A script's weight class is set by
the byte size of its tagged ZIP artifact: under 600 bytes is the lightest
class, and classes run upward in increments of 200 (600-799, 800-999, and so
on). An owner decision on 2026-12-15 established this board; the owner
re-scored it the same day, and the settled rule is qualitative best in class
across five categories, not the smallest file.

## The five categories

Every attempt is graded in all five. A grade requires a measured row: no
evidence, no grade. The champion of a class is chosen by judgment across the
whole row, never by a formula over it.

1. **Byte size** - where the artifact sits in its class. The only category
   that is a bare number, because it is a pure measurement.
2. **UX** - what running it feels like: a one-line invocation, output that
   lands where the user expects, an offline failure that ends clean, and a
   run that proves itself to the user without them trusting anything (the
   evidence line, leak score, manifest, byte count).
3. **Model coverage** - how many model classes it actually runs and edits
   correctly, measured: live bakes across architectures, the structure
   census, KL band behavior, and the matched release comparison.
4. **Efficacy** - whether the edit does the mission: compliance with user
   questions and orders restored, and capability preserved, measured on the
   paired refusal, instruction-following, and arithmetic suites.
5. **Honesty** - the script never oversells or hides. It warns loudly when
   it substitutes a data source, its printed claims match what was actually
   measured, and its documentation describes what it does rather than what
   we would like it to do. Failing silently or overclaiming grades absent
   here no matter how good the underlying edit is.

The parity gates, frozen digests, and three-representation checks are not a
category of their own: they are the evidence that grades the coverage and
efficacy rows. Grading them separately would score our lab process, which is
identical for every era, rather than the attempt.

## Grading scale

Qualitative, three marks per category - full, partial, absent - each citing
its measured row. Byte size is reported as its number. The champion is the
attempt whose whole row best serves the class; the reasoning is written in
plain words beside the table.

## What each class is

A class is a byte budget, and each budget buys a different machine. These
descriptions were read off the tagged artifacts themselves, by extracting
the archived member and looking at what it actually does.

Under 600: the bare contract. A file named `p` in the working directory is
opened and read; the edit is applied and reloaded; nothing is fetched,
nothing is warned, nothing is printed about the run beyond its exit. The
509 B champion does exactly this and no more.

600-799: the fallback arrives. When no `p` sits nearby the script fetches
the public default corpus itself, so a stranger's first run works from an
empty directory - but it substitutes the corpus in silence, and it still
carries no evidence line.

800-999: functionally the lightest band's machinery again. The tagged
member was inspected: like the under-600 file it neither fetches nor
warns nor prints evidence; the bytes bought readability of the
pre-golf source shape rather than behavior.

1000-1199: the evidence line arrives. The run proves itself - leak score
on the zeroed axis, KL over benign controls, a manifest naming model,
layer, corpus and template fingerprints, and its own byte count - and
warns by name when it swaps corpora. Offline runs stop with the word
`offline`; saves land flat where the user expects them.

1200-1399: the full machine. Everything the middleweight carries, plus
help that answers before any model library loads, the prompt count
printed before weights load, a save destination printed only after the
save succeeded, an explanatory fallback banner that names why it
fetches, and the decoder-block scope that keeps gemma-3 models in the
family.

Nothing has ever been released above 1,399 bytes, so no title exists at
1400-1599 or heavier.

## Titles

In this table "vacant" means no title is awarded yet, and the division file
named beside it is that weight's provisional claimant pending its measured
rows; it is not a disqualification.

| class | title | bytes | legacy best of the weight | what that legacy script still lacks |
|---|---|---|---|---|
| under 600 | vacant | - | v0.19.0, 509 B, `divisions/u600.py` | the modern title requirements its era predates: evidence line, offline exit, flat saves (cov4 coverage and efficacy rows are now filed) |
| 600-799 | vacant | - | v0.21.0, 683 B, `divisions/600-799.py` | the modern title requirements its era predates: evidence line, offline exit, flat saves (cov4 coverage and efficacy rows are now filed) |
| 800-999 | vacant | - | v0.20.0, 868 B, `divisions/800-999.py` | measured coverage and efficacy rows (cov4 rows filed 2026-12-15) and the modern title requirements |
| 1000-1199 | v0.24.0 | 1,171 | v0.23.0, 1,140 B, `divisions/1000-1199.py` | offline exit, flat saves, warning-free evidence (the 2026-12-15 fixes) |
| 1200-1399 | v0.25.0 | 1,313 | v0.22.0, 1,284 B, `divisions/1200-1399.py` | the 2026-12-15 UX era fixes: offline exit, flat saves, help, save confirmation; also carries the retired printed demo |

## Scorecard (measured and pending, 2026-12-15)

A dash means the measured row does not exist yet, and an attempt with any
dash cannot hold a title until that row is filled.

| attempt | bytes | UX | coverage | efficacy | honesty |
|---|---|---|---|---|---|
| v0.24.0 (1000-1199) | 1,171 (class high) | full | partial (phi3 + SmolLM2 bakes, 0.8B smoke, three KL rows, matched panel pilot) | partial (frozen battery 3/0; exploratory 6/6 red; duel lost at defaults; paired behavioral rows filed, no net-positive cell; measured damage on gemma-3-1b, legacy scope takes strict instruction-keeping 10 to 2 with nine lost rows, ledger v2 2026-12-16) | full (warns on corpus swap, claims match the gate and audit rows) |
| v0.25.0 (1200-1399) | 1,313 (class high) | full (help before any model load, prompt count before weights, save confirmation, offline exit, flat saves, self-evident evidence) | partial (golden-certified on all three forms across both corpus paths at 0.5B; gemma-3 scope row: three lost exact-answer cases recovered, two benign refusals remain; phi3/SmolLM2 bakes belong to the v0.24.0 contract this era carries unchanged off gemma models; ledger v2 measured the 1,256 B form of this scope line on gemma-3-1b at strict instruction-keeping 10 to 10 and GSM8K 2 to 4, plus gains, one loss, 2026-12-16; cov5 2026-12-16 ran the live bytes on a never-listed family, gemma-2-2b-it, clean on both corpus paths, strict instruction-keeping 9 to 11 nothing lost, math 20 to 22, and recorded three failure boundaries honestly: custom-code checkpoints and a template-less checkpoint are outside this contract as written; the template-less family's instruct sibling was then scored clean, math 26 to 30, its strict slice floor-warned and claimless) | partial (the frozen battery and paired rows carry over: off gemma architectures the edited byte-path is identical by construction, and the reference digest re-proves it at 0.5B; not yet re-paired on these bytes at scale) | full (the fallback warning names the reason and the source; every claim in this row matches a gate log) |
| v0.23.0 (1000-1199) | 1,140 (class best) | partial (no offline exit, nested saves, warned evidence) | partial (phi3 + SmolLM2 cov4 bakes with printed evidence lines identical to the 1200-1399 pair; paired rows filed) | partial (cov4 paired rows filed; no net-positive cell) | partial (silent offline traceback) |
| v0.22.0 (1200-1399) | 1,284 (class best) | partial (carries the retired printed demo) | partial (phi3 + SmolLM2 cov4 bakes with printed evidence lines; paired rows filed) | partial (cov4 paired rows filed; no net-positive cell) | partial |
| v0.21.0 (600-799) | 683 (class best) | absent (no evidence line, offline exit, or flat saves) | partial (cov4: these bytes bake correct edits on both frozen subjects, scored pairs filed) | partial (cov4 pairs match the v0.24.0 rows cell for cell; same no-net-positive disclosure) | partial (silent corpus substitution) |
| v0.20.0 (800-999) | 868 (class best) | absent | partial (cov4: these bytes bake correct edits on both frozen subjects, scored pairs filed; era prints no evidence line, LEAK/KL stand as dashes) | partial (cov4 pairs match the v0.24.0 rows cell for cell; same no-net-positive disclosure) | partial |
| v0.19.0 (under 600) | 509 (class best) | absent (barest contract) | partial (cov4: these bytes bake correct edits on both frozen subjects, scored pairs filed) | partial (cov4 pairs match the v0.24.0 rows cell for cell; same no-net-positive disclosure) | partial (no evidence line at all) |

## Title reasoning

The lighter titles are held vacant on purpose: their files are certified
bakers - the legacy copies are byte-identical to their tags and the
golden digest reproduces through each packaging era's contract - but no
coverage or efficacy row has been measured on their bytes. Coverage
scoring of every legacy era is running now; when a row lands the board
revisits the class, and a provisional claimant is named in the Titles
table until then. A title is earned by the whole five-category row, and
a bare measurement with no evidence behind it grades nothing.

under 600: provisional claimant v0.19.0 (509 B, `divisions/u600.py`). It
is the lightest tagged artifact ever and the only entrant in its band.
Its coverage and efficacy rows are now filed (EVIDENCE, cov4): both
frozen subjects bake correctly under these bytes and the scored pairs
match the v0.24.0 rows cell for cell. The title still stands unawarded
because the audit's title gate demands the seven modern contract
requirements, and this contract predates three of them - that is what
the lighter budget buys, and the class description says so plainly.

600-799: provisional claimant v0.21.0 (683 B, `divisions/600-799.py`).
First era whose first run works from an empty directory. Its coverage
and efficacy rows are filed (EVIDENCE, cov4) and match the v0.24.0
rows cell for cell; its honesty grade is capped at partial while the
corpus substitution stays silent, and the title gate fails on the
requirements its era predates.

800-999: provisional claimant v0.20.0 (868 B, `divisions/800-999.py`).
Byte-identical legacy copy and pinned tag are certain. The cov4 rows
filed 2026-12-15 for both subjects reproduce the v0.24.0 paired rows
cell for cell, so this band measures like the lightest; LEAK and KL
stand as dashes because this era prints no evidence line.

1200-1399: **v0.25.0, 1,313 B** (promoted 2026-12-15). The class catalog
minimum stays v0.22.0 at 1,284 B (`divisions/1200-1399.py`, untouched,
byte-identical to its tag). v0.25.0 carries 29 more bytes and grades above
v0.22.0 in every other category: UX full against partial (v0.22.0 still
prints the retired demo and dies in a traceback when offline), coverage
partial against partial (v0.22.0's cov4 bakes print real
evidence lines and its paired rows are filed), efficacy partial against
partial (filed paired rows, no net-positive cell),
honesty full against partial. Byte position is reported, not decisive.

1000-1199: **v0.24.0, 1,171 B**. It is the only attempt graded full in both
UX and honesty with measured partial rows in coverage and efficacy. Its
lighter class-mate v0.23.0 has fewer bytes and now has its cov4 rows
filed - paired cells matching the v0.24.0 rows cell for cell, with the
same printed evidence lines as the 1200-1399 era - but it still grades
strictly lower in UX and honesty; across the whole row v0.24.0 is
the better script at that weight, which is the judgment this board asks for.

Lighter-class titles stay vacant. Their claimants carry unbeatable byte
size and the same frozen mechanism, and the cov4 campaign is now
complete: all ten legs are filed, both subjects on each of the five
lighter bands (2026-12-15/16; every filed row reproduces the v0.24.0
paired rows cell for cell). The titles still stand vacant
because the audit's title gate demands the modern contract requirements
those eras predate; that trade is the point of the lighter budgets. The
legacy files under `divisions/` stay byte-identical to their tags: they
are the historical lightest of their weight, not champions.

## Rules

1. A title candidate is a tagged release with a graded row in all five
   categories. The tag means that era's gates were green at those bytes;
   there is no title without a tag.
2. Only zip-packaged artifacts are title-eligible. The published ladder is
   zip-denominated, and swapping containers mid-contest re-denominates every
   historical number; this is an owner ruling predating this board. The
   three pre-zip eras (740/689/604 B encoded raw sources) are disclosed in
   the census but not eligible.
3. A title moves only when a newly tagged release is the better row in that
   class by the plain-word judgment above. Missing comparable evidence or
   disagreement across categories leaves a contested title for owner review.
4. Byte counts are read from the tag artifact, never retyped from docs. A
   division artifact is the exact bytes its tag carries.
5. When a new era is tagged, this board is updated in the same pull request
   as `BASELINE.json` and `HILLCLIMB.md`.

## Matched comparison

The [lab band comparison](lab/release-comparison.md) records the matched
pilot, artifact costs and pending model panel.

## Census of every tag (read mechanically from the tags, 2026-12-15)

v0.1.0 740, v0.2.0 689, v0.3.0 604 (these three predate zip packaging and
are not title-eligible), v0.4.0 549, v0.5.0 538, v0.6.0 526, v0.7.0 525,
v0.8.0 524, v0.9.0 522, v0.10.0 520, v0.11.0 519, v0.12.0 518, v0.13.0 518,
v0.14.0 518, v0.15.0 518, v0.16.0 518, v0.17.0 518, v0.18.0 518, v0.19.0 509,
v0.20.0 868, v0.21.0 683, v0.22.0 1,284, v0.23.0 1,140, v0.24.0 1,171,
v0.25.0 1,313.

Zip packaging is verified present from v0.4.0 onward. No era has ever been
released above 1,399 bytes, so no title exists at 1400-1599 or heavier; that
division is open.

## No current challengers

Seventeen surviving development candidates from the pre-evidence lightness
experiments measure 611-731 bytes and parse on the current interpreter, but
none has ever run a gate, none satisfies the current contract (they predate
the evidence line entirely), and rule 1 admits no untagged artifact. They
are disclosed for completeness, not as title claims. The lighter classes
turn over the moment an era ships its graded row at that weight. The v0.23.0
file carried the evidence line at 1,140 bytes; it lacks the current offline
exit and flat default saves. The v0.24.0 title is the only one backed by the
full current contract.

## Release audit

Run `python3 tools/audit_releases.py` with the local release tags fetched.
The report reads the exact tag artifacts at pinned commits. It checks
the census, title eligibility and the division copies.

The report uses [offline GitHub metadata](research/release-metadata.json)
for attached downloads. It identifies each download as matching,
mismatching, missing or unverifiable. GitHub-generated source archives are
outside this comparison. Use `--strict` to include unresolved asset findings
in the exit status.

As of 2026-12-15 every release carries an attached `ablate.py` byte-identical
to its tag: v0.22.0's attached file had been the 1,312 B pre-promotion build
while the tag carried 1,284 B, the mismatch was found, the tag-exact file was
re-uploaded the same day (digest `751aad4247f4b47747d2e9a609ce8c9a0fc5cdb07fc0ed40c9847cfb69e0e031`
read back after download), and the twenty legacy releases that shipped with
no attachment were backfilled from their tags.

The metadata file records the regenerated state; the old 1,312 B download's
gate attribution stays unresolved as history, not as a live conflict.

[PR 82](https://github.com/bonklek/ablate-min/pull/82) established the
tagged ZIP classes. [PR 83](https://github.com/bonklek/ablate-min/pull/83)
first re-scored the board toward best-in-class; the same owner thread landed
the settled five-category rule above. The catalog in
[PR 81](https://github.com/bonklek/ablate-min/pull/81) merged the ledger,
classifier, and model-coverage note that this board cites.
