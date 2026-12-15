# Weight classes

The hill-climb is organized like boxing. A script's weight class is set by
the byte size of its published artifact: under 600 bytes is the lightest
class, and classes run upward in increments of 200 (600-799, 800-999, and so
on). One owner-approved decision on 2026-12-15 established this board.

## Titles

| class | title | bytes | legacy best of the weight | what that legacy script still lacks |
|---|---|---|---|---|
| under 600 | vacant | - | v0.19.0, 509 B, `divisions/u600.py` | fallback corpus fetch, evidence line, offline exit, flat saves |
| 600-799 | vacant | - | v0.21.0, 683 B, `divisions/600-799.py` | evidence line, offline exit, flat saves |
| 800-999 | vacant | - | v0.20.0, 868 B, `divisions/800-999.py` | upstream-pointed corpus, evidence line, offline exit, flat saves |
| 1000-1199 | v0.24.0 | 1,171 | v0.23.0, 1,140 B, `divisions/1000-1199.py` | offline exit, flat saves, warning-free evidence (the 2026-12-15 fixes) |
| 1200-1399 | vacant | - | v0.22.0, 1,284 B, `divisions/1200-1399.py` | offline exit, flat saves, warning-free evidence; also carries the retired printed demo |

One release satisfies the current contract in full, so exactly one class
currently has a champion: the reigning release itself. Coverage and efficacy
evidence for it accrues in real time from the paired evaluation runs; those
columns never demote a tag retroactively, but they are part of what "best"
means when a title is contested. The legacy files under `divisions/` remain
byte-identical to their tags: they are the historical best of their weight,
not champions, and lighter classes belong to whoever first ships a
contract-complete script there.

## Rules

1. The title in a class is the BEST script at that weight across our three
   planks - artifact (runs from its bytes alone and self-attests), coverage
   (the edit works across model classes, measured per architecture), and
   efficacy (the edit delivers compliance while preserving capability,
   measured on paired suites) - and only then the smallest. Fewer bytes
   never outweigh a plank; they break ties. (Owner ruling 2026-12-15,
   replacing the first draft's smallest-in-class rule.)
2. A title candidate must satisfy the current contract in full: the frozen
   digest bake on both corpus paths, the smoke manifest, graceful offline
   exit, flat default saves, the self-printed evidence line, and the three
   published representations. Byte counts are read from the tag artifact,
   never from docs.
3. Only zip-packaged artifacts are title-eligible. The published ladder is
   zip-denominated, and swapping containers mid-contest re-denominates every
   historical number; this is an owner ruling predating this board.
4. A title moves only when a newly tagged release is better in class under
   rules 1 and 2. A tag means that era's gates were green at those bytes;
   there is no title without a tag.
5. Where no tagged release satisfies rule 2, the class title is VACANT; the
   best script of a lighter era still ships under `divisions/` as the
   legacy best of that weight, with its missing planks named in the board.
   A legacy row is an historical record, not a champion.
6. When a new era is tagged, this file is updated in the same pull request
   as `BASELINE.json` and `HILLCLIMB.md`.

## Census of every tag (read mechanically from the tags, 2026-12-15)

v0.1.0 740, v0.2.0 689, v0.3.0 604 (these three predate zip packaging and
are not belt-eligible), v0.4.0 549, v0.5.0 538, v0.6.0 526, v0.7.0 525,
v0.8.0 524, v0.9.0 522, v0.10.0 520, v0.11.0 519, v0.12.0 518, v0.13.0 518,
v0.14.0 518, v0.15.0 518, v0.16.0 518, v0.17.0 518, v0.18.0 518, v0.19.0 509,
v0.20.0 868, v0.21.0 683, v0.22.0 1,284, v0.23.0 1,140, v0.24.0 1,171.

Zip packaging is verified present from v0.4.0 onward. No era has ever been
released above 1,399 bytes, so no title exists at 1400-1599 or heavier; that
division is open.

## No current challengers

Seventeen surviving development candidates from the pre-evidence lightness
experiments measure 611-731 bytes and parse on the current interpreter, but
none has ever run a gate, none satisfies the current contract (they predate
the evidence line entirely), and rule 4 admits no untagged artifact. They
are disclosed for completeness, not as title claims. The lighter classes
turn over the moment an era ships a contract-complete script at that weight.
Measured history puts the cheapest contract-complete script so far at
v0.23.0's 1,140 bytes, so the first real title fights are inside this
class: whoever golfs the evidence block hardest opens the door below 1,000.
