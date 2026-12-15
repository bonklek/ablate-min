# Weight classes

Each class groups files by the size of `ablate.py` in bytes. The current
[baseline](BASELINE.json) is a Light Heavyweight. See [the rules](RULES.md#weight-classes)
for scoring and [model coverage](research/model-coverage.md) for evidence requirements.

| Class | Bytes | Smallest catalogued file | What the history shows |
|---|---:|---|---|
| Featherweight | <600 | 509 B (v0.19.0) | Earlier verifier reference |
| Lightweight | 600–799 | 604 B (v0.3.0) | Includes the later v0.21.0 with fetched defaults |
| Welterweight | 800–999 | 868 B (v0.20.0) | Embedded sample corpus |
| Middleweight | 1000–1199 | 1140 B (v0.23.0) | Includes the v0.24.0 CLI changes |
| Light Heavyweight | 1200–1399 | 1284 B (v0.22.0) | Includes generated examples |
| Heavyweight | 1400–1599 | Open | No published entry |

Each further 200-byte range gets its own Heavyweight band when occupied.
A catalogue minimum is historical. Compare competitive results only under
the same [conditions](RULES.md#weight-classes).

## Release history by weight

Every release carries an `ablate.py` asset byte-identical to its tag;
this was audited release-by-release on 2026-12-15 after a v0.22.0 asset
mismatch was found and fixed the same day (tag-exact bytes 1,284, sha
751aad4247f4b477 read back from the re-uploaded asset). Do not transfer a
verifier result between files with different digests.

| Class | Range (B) | Release | Classifying bytes | Git bytes | Source |
|---|---:|---|---:|---:|---|
| Featherweight | <600 | [v0.19.0](https://github.com/bonklek/ablate-min/releases/tag/v0.19.0) | 509 | 509 | asset matches tag |
| Featherweight | <600 | [v0.12.0](https://github.com/bonklek/ablate-min/releases/tag/v0.12.0) | 518 | 518 | asset matches tag |
| Featherweight | <600 | [v0.13.0](https://github.com/bonklek/ablate-min/releases/tag/v0.13.0) | 518 | 518 | asset matches tag |
| Featherweight | <600 | [v0.14.0](https://github.com/bonklek/ablate-min/releases/tag/v0.14.0) | 518 | 518 | asset matches tag |
| Featherweight | <600 | [v0.15.0](https://github.com/bonklek/ablate-min/releases/tag/v0.15.0) | 518 | 518 | asset matches tag |
| Featherweight | <600 | [v0.16.0](https://github.com/bonklek/ablate-min/releases/tag/v0.16.0) | 518 | 518 | asset matches tag |
| Featherweight | <600 | [v0.17.0](https://github.com/bonklek/ablate-min/releases/tag/v0.17.0) | 518 | 518 | asset matches tag |
| Featherweight | <600 | [v0.18.0](https://github.com/bonklek/ablate-min/releases/tag/v0.18.0) | 518 | 518 | asset matches tag |
| Featherweight | <600 | [v0.11.0](https://github.com/bonklek/ablate-min/releases/tag/v0.11.0) | 519 | 519 | asset matches tag |
| Featherweight | <600 | [v0.10.0](https://github.com/bonklek/ablate-min/releases/tag/v0.10.0) | 520 | 520 | asset matches tag |
| Featherweight | <600 | [v0.9.0](https://github.com/bonklek/ablate-min/releases/tag/v0.9.0) | 522 | 522 | asset matches tag |
| Featherweight | <600 | [v0.8.0](https://github.com/bonklek/ablate-min/releases/tag/v0.8.0) | 524 | 524 | asset matches tag |
| Featherweight | <600 | [v0.7.0](https://github.com/bonklek/ablate-min/releases/tag/v0.7.0) | 525 | 525 | asset matches tag |
| Featherweight | <600 | [v0.6.0](https://github.com/bonklek/ablate-min/releases/tag/v0.6.0) | 526 | 526 | asset matches tag |
| Featherweight | <600 | [v0.5.0](https://github.com/bonklek/ablate-min/releases/tag/v0.5.0) | 538 | 538 | asset matches tag |
| Featherweight | <600 | [v0.4.0](https://github.com/bonklek/ablate-min/releases/tag/v0.4.0) | 549 | 549 | asset matches tag |
| Lightweight | 600–799 | [v0.3.0](https://github.com/bonklek/ablate-min/releases/tag/v0.3.0) | 604 | 604 | asset matches tag |
| Lightweight | 600–799 | [v0.21.0](https://github.com/bonklek/ablate-min/releases/tag/v0.21.0) | 683 | 683 | asset matches tag |
| Lightweight | 600–799 | [v0.2.0](https://github.com/bonklek/ablate-min/releases/tag/v0.2.0) | 689 | 689 | asset matches tag |
| Lightweight | 600–799 | [v0.1.0](https://github.com/bonklek/ablate-min/releases/tag/v0.1.0) | 740 | 740 | asset matches tag |
| Welterweight | 800–999 | [v0.20.0](https://github.com/bonklek/ablate-min/releases/tag/v0.20.0) | 868 | 868 | asset matches tag |
| Middleweight | 1000–1199 | [v0.23.0](https://github.com/bonklek/ablate-min/releases/tag/v0.23.0) | 1140 | 1140 | asset matches tag |
| Middleweight | 1000–1199 | [v0.24.0](https://github.com/bonklek/ablate-min/releases/tag/v0.24.0) | 1171 | 1171 | asset matches tag |
| Light Heavyweight | 1200–1399 | [v0.22.0](https://github.com/bonklek/ablate-min/releases/tag/v0.22.0) | 1284 | 1284 | asset matches tag (fixed 2026-12-15) |
| Light Heavyweight | 1200–1399 | [v0.25.0](https://github.com/bonklek/ablate-min/releases/tag/v0.25.0) | 1313 | 1313 | asset matches tag |

Rebuild the rows from a full checkout with release tags and the GitHub CLI.

```sh
gh api --paginate --slurp 'repos/bonklek/ablate-min/releases?per_page=100' | python3 tools/weight_class.py --history
```

## Original promotion log

Lower bytes win within a byte-golf contract. Each row records a
promotion verified against the contract printed by `tools/golden.py` (`CONTRACT 1` = today's
verifier + `tools/release-sha.txt`).

The original rows below retain their historical status labels and references.

[Weight-class titles](WEIGHTCLASSES.md) are a qualitative judgment across
five categories - byte size, UX, model coverage, efficacy and honesty -
with every grade citing a measured row. A tagged ZIP release is the entry bar.

| Bytes | Solver ✳ Model | Decrease | Contract | Promoted |
|---:|---|---:|---|---|
| 633 | bonklek ✳ GPT-6.2-sol + Hermes loop | −1 (−0.2%) | 1 / ref `2dd3e64f…de94` | superseded (v0.3.0 pending moved to 625) |
| 625 | bonklek ✳ GPT-6.2-sol + Hermes loop | −8 (−1.2%) | 1 / ref `2dd3e64f…de94` | superseded (v0.3.0 pending moved to 621) |
| 621 | bonklek ✳ GPT-6.2-sol + Hermes loop | −4 (−0.6%) | 1 / ref `2dd3e64f…de94` | superseded (v0.3.0 pending moved to 616) |
| 616 | bonklek ✳ GPT-6.2-sol + Hermes loop | −5 (−0.8%) | 1 / ref `2dd3e64f…de94` | superseded (v0.3.0 pending moved to 614) |
| 614 | bonklek ✳ GPT-6.2-sol + Hermes loop | −2 (−0.3%) | 1 / ref `2dd3e64f…de94` | superseded (v0.3.0 pending moved to 613) |
| 613 | bonklek ✳ Hermes loop (operator-authored) | −1 (−0.2%) | 1 / ref `2dd3e64f…de94` | superseded (v0.3.0 tagged at 604) |
| 604 | bonklek ✳ Hermes loop (operator-authored) | −9 (−1.5%) | 1 / ref `2dd3e64f…de94` | codec era: lossless exec(decompress()) wrapper; v0.3.0 (latest) |
| 634 | bonklek ✳ GPT-6.2-sol + Hermes loop | −4 (−0.6%) | 1 / ref `2dd3e64f…de94` | v0.3.0 pending |
| 638 | bonklek ✳ GPT-6.2-sol + Hermes loop | −10 (−1.5%) | 1 / ref `2dd3e64f…de94` | v0.3.0 pending |
| 648 | bonklek ✳ GPT-6.2-sol + Hermes loop | −17 (−2.6%) | 1 / ref `2dd3e64f…de94` | v0.3.0 pending |
| 665 | bonklek ✳ GPT-6.2-sol + Hermes loop | −4 (−0.6%) | 1 / ref `2dd3e64f…de94` | v0.3.0 pending |
| 669 | bonklek ✳ GPT-6.2-sol + Hermes loop | −4 (−0.6%) | 1 / ref `2dd3e64f…de94` | v0.3.0 pending |
| 673 | bonklek ✳ GPT-6.2-sol + Hermes loop | −16 (−2.3%) | 1 / ref `2dd3e64f…de94` | v0.3.0 pending |
| 689 | bonklek ✳ GPT-6.2-sol + Hermes loop | −34 (−4.7%) | 1 / ref `2dd3e64f…de94` | v0.2.0 |
| 723 | bonklek ✳ GPT-6.2-sol + Hermes loop | −8 (−1.1%) | 1 / ref `2dd3e64f…de94` | superseded |
| 731 | bonklek ✳ GPT-6.2-sol + Hermes loop | −9 (−1.2%) | 1 / ref `2dd3e64f…de94` | superseded |
| 740 | bonklek ✳ GPT-6.2-sol + Hermes loop | — | 1 / ref `2dd3e64f…de94` | v0.1.0 |

`Decrease` is versus the previous record. The current record also lives in
`BASELINE.json`. In this log, candidates that verified without a smaller file stayed as
closed PRs; tricks worth keeping are noted in `tools/GOLF_NOTES.md`.

| 625 B | 2026-12-11 | golf round 15 (8/8 PASS; frozen-call constraint: template call verbatim, five edits elsewhere: [[],[]] bind, list += row-slice, >>1, in-place w-= bake); re-baselines 633 B |

| 621 B | 2026-12-11 | golf round 16 (621 PASS; drop the y bind — call s.model directly, read len(m.model.layers)); re-baselines 625 B |

| 616 B | 2026-12-11 | golf round 17 (2/8 PASS 616+618, 0 crashes; walrus-bound hidden_states + [len(h)-1>>1][:,-1]; save (a+[default])[0]); re-baselines 621 B |

| 614 B | 2026-12-11 | golf round 18 (614 PASS; save-line FORM REVERSION *a or[d] beats (a+[d])[0] — bytes alone adjudicate); re-baselines 616 B |

| 613 B | 2026-12-11 | round 20 (manual batch while pod ran): decline test p[0]=="." -> p[0]<"0" — lexicographic floor, corpus-verified; torch-star SHADOWS builtin sum (new trap, T2 dead); re-baselines 614 B |
| 604 B | 2026-12-11 | codec era opens (owner order: release = maximally-but-losslessly compressed): raw-deflate(wbits=-15,mem9)+b85 wrapper, 613 B source -> 604 B file; traps: import binds modules not names (phantom prefixless shapes), formula byte counts lie (measure the file), lzma/bz2 container overhead loses at this size, marshal(bytecode) = 1850 B dead, raw stream needs ,-15 at decompress |
| 549 | 2026-12-11 | zipapp era: ablate.py is a valid zip whose member `__main__.py` is the 613 B source; `python ablate.py` runs the archive, `unzip ablate.py` reconstructs it. Gate: SHA-EQUAL, RELOAD-OK, leak 0.000610, BYTES 549, exit 0. zstd/bz2/lzma members measured worse (441/490/479 raw vs deflate 429). |
| 538 | 2026-12-11 | repetition-first source rewrite (pod g23): raw source GREW 613->621 but compresses better (archive 549->538). Gate: SHA-EQUAL, RELOAD-OK, leak 0.000610, BYTES 538, exit 0. First sub-record round since the zipapp switch; brief v22 (archive-byte anchor, sources-only) unblocked it. |
| 526 | 2026-12-11 | pod g25 (first astra:medium fleet, 8/8 productive): 629 B source, denser repetition (split embed/proj bake branches share the ger tokens; explicit None tails). Gate: SHA-EQUAL, RELOAD-OK, leak 0.000610, BYTES 526, exit 0. Walkthrough re-transcribed and sha-checked (three-representations rule) at promotion. |
| 525 | 2026-12-11 | pod g26: duplicate the o_proj/down_proj bake branches verbatim (+35 B source, -1 B archive). Gate: SHA-EQUAL, RELOAD-OK, leak 0.000610, BYTES 525, exit 0. First 6.3-astra fleet (g27) independently tied 525. Walkthrough re-transcribed + sha-checked (WT4) at promotion. |
| 524 | 2026-12-11 | pod g28 (6.3-astra fleet): rebind the hidden-states walrus from h to p -- same source length (664 B), one more repeated token, archive -1. Gate: SHA-EQUAL, RELOAD-OK, leak 0.000610, BYTES 524, exit 0. Two pods produced this shape independently; a second, distinct 524 shape also exists (alternate-shape note). |
| 522 | 2026-12-11 | pod g29 (6.3-astra fleet): rename the weight-loop variable w to e -- each bake line then spells only the two live one-char names. Same 664 B source, archive -2. Gate: SHA-EQUAL, RELOAD-OK, leak 0.000610, BYTES 522, exit 0. Three pods hit this shape independently. |
| 520 | 2026-12-11 | pod g30 (6.3-astra fleet): bucket list v->r, rebound in place by the stack-normalize line -- all three hot lines now spell one name r. Same 664 B source, archive -2. Gate: SHA-EQUAL, RELOAD-OK, leak 0.000610, BYTES 520, exit 0. Five pods hit this shape independently. |
| 519 | 2026-12-11 | pod g31 (6.3-astra fleet): retire the `_` throwaway (argv unpack into p), hoist the bucket-list init, split stack and normalize onto their own lines. Same 664 B source, archive -1. Gate: SHA-EQUAL, RELOAD-OK, leak 0.000610, BYTES 519, exit 0. |
| 518 | 2026-12-11 | pod g32: split the three imports onto their own lines (line-start repetition). Same 664 B source, archive -1. Gate: SHA-EQUAL, RELOAD-OK, leak 0.000610, BYTES 518, exit 0. Owner closed the byte climb here (size budget relaxed to ~10 KB); focus moves to robustness. |
