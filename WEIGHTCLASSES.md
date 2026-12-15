# Weight classes

The hill-climb is organized like boxing. A script's weight class is set by
the byte size of its published artifact: under 600 bytes is the lightest
class, and classes run upward in increments of 200 (600-799, 800-999, and so
on). An owner decision on 2026-12-15 established this board; the owner
re-scored it the same day from "smallest in class" to "best in class," and
the definition of best settled into the five categories below.

## The five categories

Every attempt is graded in all five. A grade requires a measured row: no
evidence, no grade. The champion of a class is chosen by judgment across the
whole row, not by any formula over it.

1. **Byte size** - where the artifact sits in its class. The only category
   that is a bare number, because it is a pure measurement.
2. **UX** - what running it feels like: a one-line invocation, output that
   lands where the user expects, an offline failure that ends clean, and a
   run that proves itself to the user without them trusting anything (the
   evidence line, leak score, manifest, byte count).
3. **Model coverage** - how many model classes it actually runs and edits
   correctly, measured: live bakes across architectures, the structure
   census, and KL band behavior.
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
plain words beside the table, never compressed into a score.

## Scorecard (measured and pending, 2026-12-15)

A dash means the measured row does not exist yet, and an attempt with any
dash cannot hold a title until that row is filled.

| attempt | bytes | UX | coverage | efficacy | honesty |
|---|---|---|---|---|---|
| v0.24.0 (1000-1199) | 1,171 (class high) | full | partial (phi3 + SmolLM2 bakes, 0.8B smoke, three KL rows) | partial (frozen battery 3/0; exploratory 6/6 red; duel lost at defaults; phi3 arithmetic -5) | full (warns on corpus swap, claims match the six-leg gate rows) |
| v0.23.0 (1000-1199) | 1,140 (class best) | partial (no offline exit, nested saves, warned evidence) | partial (same mechanism, unmeasured on these bytes) | - | partial (silent offline traceback) |
| v0.22.0 (1200-1399) | 1,284 (class best) | partial (carries the retired printed demo) | - | - | partial |
| v0.21.0 (600-799) | 683 (class best) | absent (no evidence line, offline exit, or flat saves) | - | - | partial |
| v0.20.0 (800-999) | 868 (class best) | absent | - | - | partial |
| v0.19.0 (under 600) | 509 (class best) | absent (barest contract) | - | - | partial |

## Titles

1000-1199: **v0.24.0, 1,171 B**. It is the only attempt with full grades in
UX and honesty and measured partial rows in coverage and efficacy. Its
lighter class-mate v0.23.0 has fewer bytes but grades strictly lower in UX
and honesty and has no efficacy row at all; across the whole row v0.24.0 is
the better script at that weight, which is the judgment this board asks for.

All lighter classes are **provisional pending rows**: their claimants carry
unbeatable byte size and the same frozen mechanism, but they have dashes in
coverage and efficacy, so no title is awarded until the scoring campaign
fills those rows. That campaign gives each legacy champion coverage bakes, a
paired efficacy run on its own edited output, and an honesty audit of its
runtime warnings against its documentation; it runs behind the live coverage
work now on the machines.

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
   class by the plain-word judgment above.
4. Byte counts are read from the tag artifact, never retyped from docs. A
   champion artifact is the exact bytes its tag carries.
5. When a new era is tagged, this board is updated in the same pull request
   as `BASELINE.json` and `HILLCLIMB.md`.

## Legacy artifacts and census

`divisions/` holds each weight's lightest tagged artifact, byte-identical to
its tag: u600 v0.19.0 509 B, 600-799 v0.21.0 683 B, 800-999 v0.20.0 868 B,
1000-1199 v0.23.0 1,140 B, 1200-1399 v0.22.0 1,284 B. A legacy file is the
historical lightest of its weight, not necessarily the champion.

Census of every tag, read mechanically 2026-12-15: v0.1.0 740, v0.2.0 689,
v0.3.0 604 (these three predate zip packaging), v0.4.0 549, v0.5.0 538,
v0.6.0 526, v0.7.0 525, v0.8.0 524, v0.9.0 522, v0.10.0 520, v0.11.0 519,
v0.12.0 518, v0.13.0 518, v0.14.0 518, v0.15.0 518, v0.16.0 518, v0.17.0
518, v0.18.0 518, v0.19.0 509, v0.20.0 868, v0.21.0 683, v0.22.0 1,284,
v0.23.0 1,140, v0.24.0 1,171. Zip packaging is verified present from v0.4.0
onward. No era has shipped above 1,399 bytes, so the 1400-1599 class has no
entrant.

Seventeen surviving development candidates from the pre-evidence lightness
experiments measure 611-731 bytes and parse on the current interpreter, but
none has ever run a gate and rule 1 admits no untagged artifact. They are
disclosed for completeness, not as title claims.
