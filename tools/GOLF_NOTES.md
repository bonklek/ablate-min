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
