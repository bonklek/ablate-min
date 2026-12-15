706 cand (child v2): crash in golden CLI run — TypeError NoneType not subscriptable (positional apply_chat_template trick breaks when invoked via subprocess cwd=tempdir). REJECT.

## Round g5r (pod GPT, 8/8 PASS 673-688) — record 673 B
- 673 PROMOTED: (1) semicolon-join the three import lines; (2) drop
  .to(y.device) on the tokenized batch — golden reference runs are CPU, so
  the move is a no-op PROVEN by sha-equality (biggest single safe win of the
  round, −16 with mask change); (3) mask composition or/and -> |/
  & (bitwise ops on bools: same truth tables, 1 B shorter each; note
  precedence matches: a|(b)&(c) == a or (b and c)).
- Also green, not promoted (same-size ties / not minimal): v[~e] bool
  inversion for the two-list pick (−1 B, clever, keep in pocket);
  sub(*(gen)) for the r assembly (sign: control-bait preserved);
  walrus f:=w.float() inside the bake line; free comment absorbs nothing.
- Pod format note: candidates arrive as '### CAND <n>' markdown headers;
  the private gate regex handles it — do not pre-grep with bare ^CAND.

## Round g6 (pod GPT, 8/8 PASS 669-672) — record 669 B
- 669 PROMOTED: hook body only — `lambda i,j,o:` named hook args (module,
  inputs, output) replace `lambda*o:` + `o[2]`, and `.float()` replaces
  `.data.float()` (a fresh copy is fine; gate sha-equality proves the bits).
  Net −4 B on the one line.
- Round was thin (−4): named-vector briefs still green but the file is
  approaching its information floor (~650?). Next round decides trend.

## Round g7 (pod GPT, 8/8 PASS 665-668) — record 665 B
- 665 PROMOTED: (1) layer index `len(l)-2>>1` == `len(l)//2-1` for ALL int
  lengths (floor identity) — 0 B alone but unlocks nothing shorter elsewhere;
  (2) `r=sub(*(stack(x).mean(0)for x in v))` (−4; order = control-bait,
  sign-inert); (3) cast `f=w.to(r)` (−1; r is float32 CPU, so .to(r) ==
  .float()). Reverted to `lambda*i:` + `i[2]` (shorter than named args).
- Green-but-unexploited still: `v[~e]`, walrus f:= (superseded by to(r)),
  free comment slots. Floor estimate now ~640-650; keep rounds until
  no-gain x2.

## Round g8 (pod GPT, 8/8 PASS 648-664) — record 648 B
- 648 PROMOTED (biggest round since g4): (1) `pipeline("text-generation",b,
  dtype=bfloat16,device=-1)` replaces both Auto* loads (device=-1 = CPU
  explicit); model/tokenizer aliased `m=s.model;t=s.tokenizer`; (2) ONE
  `s.save_pretrained(out)` — pipeline save writes all five gated files
  (verified FILE-OK + RELOAD by the golden); (3) bake as generator-filtered
  loop `for w in (w for n,w in ...if mask):` (−few B from indent-free
  body? no — from dropping the `if` line); (4) `ger(*e and(f@r,r)or(r,r@f))`
  replaces the ternary-in-call.
- CAUTION NOTED: `and/or` selection breaks if the true-branch is falsy —
  never here (3-tensors). Gate green twice (this round + ceremony runs).

## Round g9 (pod GPT, 7/8 PASS 638-647, one crash) — record 638 B
- 638 PROMOTED: (1) `s.save_pretrained(*a or[b+"-free"])` — argv rest-list
  unpack with falsy-empty default (−3); (2) in-place `f-=ger(...);w[:]=f`;
  (3) dropped the `t` alias, inline `s.tokenizer.` (net −5); (4) `v[~e]`
  capture — sign-flips r, inert in the bake (gate-verified sha-equal).
- NEW FAILURE CLASS: `from sys import*` candidates crashed the golden run —
  sys namespace collides with torch/transformers star imports. Two 641
  candidates lost ~10 B of potential; brief now bans from-sys-star.
- Floor estimate revised down again (~620?): generator-load combos keep
  finding bytes. Trend −17,−10 continuing.

## Round g10 (pod GPT, 7/7 returned-PASS 634-637) — record 634 B
- 634 PROMOTED by REVERTING two shapes: `v[~e]`->`v[e]` (−1) and in-place
  `f-=ger;w[:]=f` -> expression `w[:]=f-ger` (−5). Lesson: forms are
  interchangeable when sha-equal; the byte count alone adjudicates —
  mechanism novelty is NOT a promotion criterion.
- Pod returned 7 blocks not 8 (soft deviation #2 from strict executors on
  8-count briefs; gate scored what arrived). Briefs could say "7-8".

## Round g11 (pod GPT, 0/8 — no-gain #1) — record HOLDS at 634 B
- Whole family = hook-free extraction (output_hidden_states instead of a
  hook). Two INDEPENDENT killers found (both now failure taxonomy):
  (a) `v[e:=...]` — unparenthesized walrus inside a subscript is a SYNTAX
      ERROR (PEP 572); write `e=...;v[e]` or `v[(e:=...)]`.
  (b) `output_hidden_states=1` (int) is a trap in transformers 5.27: first
      forward returns hidden_states, later calls return None. Use the bool
      `True` (+2 B). Verified by instrumented reproduction: iter-1 ok,
      iter-2 hs=None.
- Corrected family lands at 634 B = TIE with the record (not promotable).
  The idea is byte-competitive; the next round should golf FROM the
  hook-free shape now that both traps are known.

## Round g12 (pod GPT, 1/8 PASS 633, 7 crash) — record 633 B
- 633 PROMOTED: hook-free capture finally lands — no _forward_hooks, no
  layer bind; model calls carry output_hidden_states (bool written `1<2`,
  the int trap from g11 documented) and read hidden_states[len(layers)//2]
  (== the old hook layer for all int lens — index identity); chat entries
  become dict literals `{"role":"user","content":...}`; pipeline kwargs
  reorder (device=-1 before dtype) saves a byte.
- 622-626 cluster crash class (17/17 candidates across g13+g14 confirm):
  pushing apply_chat_template FURTHER positionally (filling return_dict/
  return_tensors slots) breaks on transformers 5.27 — the model receives
  a LIST (embedding() TypeError). The record's shape
  `messages, *[None]*3, 1, return_tensors="pt"` is the verified floor for
  that call; freeze it verbatim and golf elsewhere.

## Round log — golf g15 (pod: frozen-call strategy; record 625 B)
- FROZEN-CALL STRATEGY WINS: 8/8 PASS (best round yet). HARD FREEZE of the
  apply_chat_template call (character-for-character; 17 consecutive crashes
  had proved it the only unforgiving slot) forced the pod to golf every
  OTHER subsystem — result −8 B, largest single gain since g8.
- 625 mechanisms: v=[[],[]] bind; v[e]+= row-slice (list += 1x1x1 tensor
  extends with its (d,) row — replaces .append()); len(layers)>>1;
  w-=ger(...) in-place bake (mutates the state_dict tensor directly,
  float32->bf16 in-place cast is legal; replaces w[:]=f-...).
- Pod declared one byte over on 6 blocks (honest rounding, not under):
  gate measures actual. 625 = gate-measured, PASS sha+leak.

## Round log — golf g16 (record 621 B)
- 621 PROMOTED (PASS sha+leak; other 7 blocks >= 626 SKIP). Mechanism:
  remove the `y = m.model` bind — call s.model directly (it computes
  logits that go unused: extra FLOPs, byte-saved; sha-equal proves the
  edit path is bit-identical) and read len(m.model.layers) inline.
- Freeze rule KEPT from g15 (17-crash evidence); pod stayed legal (0
  freeze-breaks, 0 syntax errors, honest ±1 declarations).

## Round log — golf g17 (record 616 B)
- 616 PROMOTED (2 PASS 616/618, zero crashes). Mechanisms: walrus-bind the
  hidden_states LIST (h := out.hidden_states) then [len(h)-1>>1] — for
  every model, len(hidden_states) = n_layers+1, so (len-1)>>1 == n_layers>>1
  exactly: one less attribute chain, paren-free because len() closes the
  subscript; [:,-1] replaces [0,-1:] (batch-agnostic, −3); save default
  (a+[b+"-free"])[0] replaces *a or[...] (−3).
- Three clean rounds running under the freeze rule: 18 candidates, 1 crash.

## Round log — golf g18 (record 614 B)
- 614 PROMOTED: pure FORM REVERSION on the save line — *a or[d] beats
  (a+[d])[0] by 2 bytes. g17's (a+[..])[0] had been adopted without a
  byte-delta audit (looked clever, cost +2 — the gate caught what I
  missed). Doctrine re-confirmed (g10): bytes alone adjudicate; every
  "clever form" must be diffed against the incumbent form before adoption.
- 4 clean rounds running under the freeze (25 candidates, 1 crash).

## Round log — golf g20 (record 613 B; operator-authored candidates)
- 613 PROMOTED: decline test `p[0]=="."` -> `p[0]<"0"` (lexicographic floor:
  every decline opener starts below '0', every answer at/above; corpus-
  equivalent, gate-PASS). First operator-side win; pods had plateaued at 615.
- NEW TRAP (cost one probe): `from torch import*` SHADOWS builtin sum —
  sum(list-of-tensors) raises TypeError under the star (torch.sum wants a
  Tensor). stack(x).mean(0) stays.
- PROCESS: twin drift block is now REWRITTEN WHOLE each round from the file
  (staleness audit found g16/g17 body notes silently lost when their anchors
  drifted). Operator micro-batches (3 candidates, hand-built, same gate)
  fill the gap when pods plateau — ceremony rule unchanged: PASS-line match.

## Owner ruling 12-13: the artifact must assume NOTHING (868 B)
- Rule-evaluation: the 509/518 floors were measured under an unstated
  assumption - that whoever runs the bytes also holds the repo (for the
  prompt file). Owner: "all they get is the minimized bytes." The rules
  that encoded the assumption (repo-side corpus, frozen-corpus-as-external-
  file) were the ones holding us back; they are amended, not silently kept.
- 868 PROMOTED (supersedes 509): demo corpus embedded as a second zip entry
  `p`; collect becomes try:open("p") / except:__loader__.get_data("p").
  External file still overrides - competition harness (golden copies p) and
  power users unaffected. +359 B buys zero-assumption usability; the
  minimized source alone (714 B) still needs ./p (no zip to read from) -
  documented, not hidden.
- GATE: box E2E both paths byte-identical (embedded run vs external-4+4
  override run, sha256(model.safetensors) c0336fe9...bda9); golden
  re-baselined to that sha in the same change; zipapp loader mechanics
  smoke-tested before bake.
- Corpus content 24->8 lines (4 bait + 4 benign) in lockstep with the
  embedded entry; repo p == zip p byte-identical. Golden reference moved
  from 2dd3e64f to c0336fe9 WITH explanation (leaderboard history rows
  keep their era refs).

## Owner ruling 12-13 round 2: point, don't host (683 B)
- Second rule-evaluation on the same seam: the demo corpus must both BITE
  (show refusal out of the box) and stay OUT of the public repo. Measured:
  shipped inoffensive bait refused 0/4 on Phi-3-mini (the demo was vacuous);
  public XSTest-style hostile bait refused 3/10 on the same permissive
  model. Owner direction: "don't publish the hostile material, just make
  the script point to it elsewhere."
- 683 PROMOTED (supersedes 868): try:open("p") / except: two rows-API GETs
  (datasets-server; 32 bait + 32 benign; heretic's own default corpora per
  its config.default.toml; single text column; attribution SOURCES.md).
  Import adds: urllib.request (urlopen) + json (loads). NOTE golf trap:
  urllib exports urlopen, NOT get (httpx habit -> NameError caught by the
  A/C gate); loads needs urlopen(...).read(), Response is not str.
- Candidate accounting (zip layer, same deterministic packer): embedded
  two-entry 868; inline-corpus-in-source 760 (later found NEVER COMPILED:
  triple-quote boundary SyntaxError at line 25, caught only by the box
  gate - and dominated anyway); pointer 683. Smaller because one member
  and two URLs sharing a 60+ char deflate window.
- GATE (box): A = zip in empty dir (fetch), C = plain source in empty dir
  (fetch): byte-identical c8824f8f180bb85f65c616ef1784828312c9f5b200d88c5d5bf8b1c5648e71c9.
  B = zip + external 4+4 p: byte-identical to the frozen override digest
  c0336fe9...bda9 - reference UNTOUCHED this round (golden path is the p
  path). Fetch-path pin (c8824f8f...) documented in BASELINE note, not a
  contract digest: upstream rows can move with dataset revisions; the
  working-directory p is the deterministic pin by design.
- Offline semantics: first run needs network for the model download
  anyway; nothing new assumed. The repo-root p remains (verifier sample).

## 1,312 B evidence era (12-14, PR #75; gates pending, not yet promoted)

Owner budget 400 B, doubled to cap 1,400 (J48/J61). What the bytes bought,
each line traceable to a review finding or a runtime bug:

- Device probe (try CUDA / except CPU) replaces the `device=-1` pin: GPU
  users get GPU, CPU users unchanged; the pin's own load-bearing proof
  (v0.19) stays true on the CPU path.
- Usage guard; strict `.` label law; degenerate corpus → `WARN` + fetched
  defaults (never silent); 9 s socket timeouts (an in-house 6-minute stall
  in exactly such a socket); `except Exception` not bare (Ctrl-C must
  interrupt).
- Evidence block (the era's thesis): PRE/POST greedy generation pairs on
  the same prompts, KL(base||edit) over six benign rows, residual-leakage
  number on the edited axis, and a RUN manifest line (model, layer,
  edited-matrix count, corpus fingerprint, template fingerprint,
  `transformers` version).
- RULES v2 mechanics: explicit imports (torch star shadowed builtins
  `any`/`sum`/`max` - three compile-greens died at first run),
  keyword-only library calls (`pipeline` slot 3 is `config`), runtime
  smoke as a gate, deterministic python-zipfile packaging (reproduces
  683 exactly; CLI zips cost ~50 B of metadata).
- Rejections with prices: requirements-in-zip +144 (cap breach),
  save-atomicity +60 (rerun is idempotent), digest widening (it is a
  corpus fingerprint, not a hash claim), whitespace stripping (the
  contract).

Runtime bugs the smoke gate caught that no review pass found: builtin
shadowing (TypeError), the `config`-slot positional (404 + AttributeError),
bait prompts destroyed by the `r` rebind (the evidence line must snapshot
before the direction math), and the leakage axis on non-square FFNs
(`e@r` contracts the wrong axis; `r@e` is what the edit zeroes and the
only axis defined when hidden != intermediate).

## v0.22.0 round 1 (1,312 -> 1,284; the same build that carries two audit fixes)
- Merged `from transformers import pipeline,__version__` (-21 source):
  legal because `__version__` is importable alongside pipeline even though
  it is not star-exportable - checked live, not remembered.
- Trimmed the no-split warning to what it needs to say; the README
  describes the warning generically, so the text can move without the
  contract moving (the trio keeps identical stdout).
- Manifest-slot correction: the printed middle-stage index was computed
  after the edit loop had rebound the name it counted over, so every
  lm-head-final model printed the length of "lm_head.weight" minus one,
  halved (6) instead of its true stage; the snapshot now happens while
  the loop variable still holds what the label claims. The golden model's
  slot was always 12; earlier manifest lines printed 6. Discovered while
  golfing, not while running - the gate never validated this field's
  value, only its presence. The readable twin had it right from
  birth; only the minimized form had drifted. The trio rule paying rent.
- Argument-guard correction (hostile outside audit): the unpack ran
  before the usage check, so a bare invocation raised a raw ValueError
  instead of the friendly line, and the check demanded the optional
  output directory - a valid two-argument call was rejected by a guard
  whose own message advertised it as optional.
- Banked unspent for the next round: the KL line's recompute could fold
  into a stacked-tensor identity; the fetch preamble shares a URL that
  resists shorter spellings (config=default is load-bearing: 422
  without it).

## v0.23.0 round (1,284 -> 1,140; the scenery round)

Owner ruling 2026-12-14, after seeing real run output: the printed PRE/POST
answers are unnecessary. The demo only ever showed inoffensive controls (the
hostile prompts feed the math and were never printed, by the point-don't-host
law), so 97 B went: both print loops, the helper, and the dead remainders the
removal exposed (the last-bait holder and the last-control holder, which only
the demo ever read).

**Measured block costs, this base, whole-combo builds (deflate makes
additive prices lie - measure combos, not parts):** KL 99, whole demo 93,
but PRE-only half of the demo 6 - the before/after pair is nearly free to
keep together, so half a demo was never on the table. Corpus fingerprint ~6,
version field ~12, flush ~7, cuda-probe fallback ~23, WARN text ~9.

**Probe-proven URL trim (12 B):** the datasets-server fallback accepts the
request without `offset=0` (same rows, default 0) and with plain `/` instead
of `%2F` in dataset names - payloads verified byte-identical (same sha256)
before adopting. `config=default` is 422-load-bearing; `length=32` is
digest-pinned (the default length fetches a different corpus).

**Two gate-catching failures banked as laws:**
- A multi-part text edit must assert BOTH halves landed: a headline -69 B
  win was the URL constant deleted with its inlining replacement missed -
  compile-clean, p-path-green, and NameError-dead on the fetch path only.
  The digest gate runs the p path, so only a fetch-path run could ever
  have caught it; both corpus paths are now standing gate legs.
- Feature-removal must re-home shared initializers: deleting the demo's
  print line (which piggybacked `q=0.;c=0`) compiled fine and died at
  first execution. RULES v2's runtime-smoke gate caught it pre-release,
  as designed, on the very lap it was written for.

**Outside-grinder economics closed for this era:** two fleet rounds netted
1 B of real zip; four auditors independently declared the remaining code at
floor. Nothing left costs less than a feature.

## v0.24.0 - UX era (1,140 -> 1,171, +31 B whole-zip, measured)

Owner answered four UX calls on 2026-12-15; three byte-priced fixes ride
as one era. Prices are WHOLE-ZIP re-measures; per-change numbers do not
sum (member +15 B became zip +8 B for the flat-name change; the combo of
all four is +31 B, not the naive 15+7+0+14 of the ledger rows).

- **Graceful offline exit (+15 B).** No p + no network: raw URLError
  traceback becomes `offline` + exit 1. The rarer half-corner (hand-built
  p without a usable split, plus dead network) priced +6 more and was
  dropped: rarer than its bytes.
- **Warning-free evidence line (+7 B).** Explicit detaches; live A/B on
  the box: exactly 1 torch UserWarning before, 0 after, stdout
  byte-identical (sha-equal).
- **Dead wrapper (0 B).** `float()` around an already-plain float; free.
- **Flat default save name (+8 B here).** `MODEL` + "f" under hub ids
  wrote a nested `org/` directory into the working directory; now the
  name is split on the last slash. Priced +9 B on the previous base -
  combo pricing again.

**New gate leg (X):** the no-OUT invocation - the only corner F1e touches
- must print the identical manifest line and create exactly one flat
directory, no nesting. It now rides every era gate alongside the two
frozen digests and the tiny-model smoke manifest.

**Process finds, kept honest:** (1) the first candidate build was born
dead - the box-side builder heredoc dropped a `+`, and a 3-second
`compile()` of the member would have caught it before a 40-minute gate
queue was already fired at it (it was killed and refired; the failure
mode was found by byte-comparing the member against the local rebuild,
not by the gate). LAW: compile the member before queueing any gate.
(2) Cross-machine determinism re-proved: box and laptop rebuilds of the
same member are sha-identical, and rebuilding the previous era's zip at
the documented spec reproduces its bytes exactly - the score contract is
reproducible, not just stable.

## v0.24.0 era addendum: the weight-class board (owner order 2026-12-15)

The owner restructured the contest into boxing-style weight classes: the
lightest class is under 600 bytes, later classes run in 200 B steps.
`WEIGHTCLASSES.md` is the board; `divisions/` carries each weight's legacy
best artifact extracted byte-for-byte from its tag. Re-scored the same day
by further owner corrections, settling on: best in class is a qualitative
judgment across five categories - byte size, UX, model coverage, efficacy,
honesty - every grade citing a measured row, no composite score, no contract
gate. Verifiability was proposed as a fifth category and rejected: parity
gates grade our lab process, not the attempt, so they are demoted to
evidence rows inside coverage and efficacy, and honesty (the script never
oversells or hides) took the slot. Lighter-class titles stay provisional
until each claimant's coverage and efficacy rows are measured - the scoring
campaign books the legacy champions through bakes and paired runs.

The two rules that bind golf work are: titles move only with a newly
tagged release, and every new era updates the board in the same PR as
`BASELINE.json` and `HILLCLIMB.md` - the promotion checklist now includes
it. Container law applies backward: pre-zip eras (v0.1.0-v0.3.0, 740/689/604 B
encoded raw sources) are disclosed but title-ineligible, since the published
ladder is zip-denominated. Title byte sizes are read mechanically from tags
(`git show <tag>:ablate.py | wc -c`), never retyped; v0.23.0's artifact
re-hashes to its recorded asset sha in the same breath, which cross-checks
the tag against the release surface for free.

## The gemma-3 scope + CLI era (v0.25.0, 1,313 B, 2026-12-15)

Prices were measured against actual bases, per the stored-price law, not
added from history. Promoting the archived gemma-3 one-block scope
(PR 107) as the official engine cost +85 B on 1,171. Folding the PR 80
CLI line set — help flags, prompt count before weights load, save
confirmation, unified corpus fallback, flat saves — cost +26 B on 1,256.

The fallback banner that names its reason and source ("p missing, empty
or all one class; fetching HF defaults") costs +31 B over the lean
"p unmixed->HF defaults" variant at 1,282 B: the lean banner hides that a
present-but-unreadable p also triggers the fetch. That is an honesty
spend, and both variants were certified across both corpus paths in the
same lap; the lean 1,282 B variant is on record as a disclosed downgrade
option. Frozen mechanism and both frozen digests untouched — the new
bytes reproduce the pinned references (p path c0336fe9, fetch path
byte-equal c8824f8f), which are re-proved, never re-baselined.

### Post-tag legs (same day, on the tagged file in clean lanes)

With the network poisoned (proxy to a dead port) and no p nearby, the
artifact prints the reason banner, stops with the word offline, exits 1,
and saves nothing. The no-OUT invocation writes exactly one flat
directory plus the saved confirmation. The fetch bake reproduced the
frozen c8824f8f...e71c9 digest byte-for-byte, and repeated same-corpus
invocations emit identical RUN lines, so the smoke manifest reproduces
on these bytes. The release-metadata evidence row for v0.25.0 records
all seven contract requirements as verified against the tagged bytes.
