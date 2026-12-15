# Weight classes

The hill-climb is organized like boxing. A script's weight class is set by
the byte size of its published artifact: under 600 bytes is the lightest
class, and classes run upward in increments of 200 (600-799, 800-999, and so
on). One owner-approved decision on 2026-12-15 established this board.

## Belts

| class | champion | bytes | tag | artifact | what that script does and does not do |
|---|---|---|---|---|---|
| under 600 | v0.19.0 | 509 | `v0.19.0` | `divisions/u600.py` | reads a corpus file `p` from the working directory (no fallback fetch); prints no evidence; no offline handling |
| 600-799 | v0.21.0 | 683 | `v0.21.0` | `divisions/600-799.py` | fetches its fallback corpus from public upstream data; no self-printed evidence line |
| 800-999 | v0.20.0 | 868 | `v0.20.0` | `divisions/800-999.py` | ships its demo corpus inside the zip (a design the owner later reversed: hostile material now stays upstream) |
| 1000-1199 | v0.23.0 | 1,140 | `v0.23.0` | `divisions/1000-1199.py` | the full modern contract except the 2026-12-15 fixes: offline runs end in a raw traceback, default saves nest under the hub id, and the evidence line arrives with a warning |
| 1200-1399 | v0.22.0 | 1,284 | `v0.22.0` | `divisions/1200-1399.py` | the evidence era as originally shipped, including the printed before/after demo answers the owner later retired |

The reigning release, `ablate.py` at the top of this repository, is what
users should run; holding a class belt is a byte record, not a recommendation.
Every belt artifact is the exact file its tag carries, byte for byte, and the
same tag passed that era's full gate chain at ship time.

## Rules

1. Belt = the smallest tagged release whose artifact measures inside its
   class. Byte counts are read from the tag artifact, never from docs.
2. Only zip-packaged artifacts are belt-eligible. The published ladder is
   zip-denominated, and swapping containers mid-contest re-denominates every
   historical number; this is an owner ruling predating this board.
3. A belt moves only when a newly tagged release is smaller inside that
   class. A tag means that era's gates were green at those bytes; there is
   no belt without a tag.
4. Each row names its era's contract honestly. A lighter class is lighter
   because that era predated contract features, not because bytes are magic.
5. When a new era is tagged, this file is updated in the same pull request
   as `BASELINE.json` and `HILLCLIMB.md`.

## Census of every tag (read mechanically from the tags, 2026-12-15)

v0.1.0 740, v0.2.0 689, v0.3.0 604 (these three predate zip packaging and
are not belt-eligible), v0.4.0 549, v0.5.0 538, v0.6.0 526, v0.7.0 525,
v0.8.0 524, v0.9.0 522, v0.10.0 520, v0.11.0 519, v0.12.0 518, v0.13.0 518,
v0.14.0 518, v0.15.0 518, v0.16.0 518, v0.17.0 518, v0.18.0 518, v0.19.0 509,
v0.20.0 868, v0.21.0 683, v0.22.0 1,284, v0.23.0 1,140, v0.24.0 1,171.

Zip packaging is verified present from v0.4.0 onward. No era has ever been
released above 1,399 bytes, so no belt exists at 1400-1599 or heavier; that
division is open.

## No current challengers

Seventeen surviving development candidates from the pre-evidence lightness
experiments measure 611-731 bytes and parse on the current interpreter, but
none has ever run a gate, and rule 3 admits no untagged artifact. They could
challenge the 600-799 belt only by being released as a tagged era of their
own, gates and all. Until then the board moves only when a new era is
tagged.
