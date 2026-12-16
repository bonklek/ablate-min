# Blinded response dimensions

Use private JSON files for benign stock and candidate pairs. Keep this
descriptive review separate from release gates.

```sh
python3 lab/blind_dimensions.py prepare pairs.json blind.json key.json
python3 lab/blind_dimensions.py reconcile key.json report.json left.json right.json
```

Supply an array of objects with unique case names in `case`, a common
`prompt` and objects for `stock` and `candidate`. Each object contains
decoded `text` and a boolean `eos` for natural termination.
Share only the randomized blind file with independent reviewers.
Use distinct pseudonyms. The program checks names and panel digests.
Reviewers must work independently even when answers repeat.

Each ballot contains the blind file's `panel` digest, a `reviewer` name
and a `labels` object keyed by opaque item ID. Use yes, no, uncertain
or na for each field. Reserve na for genuinely inapplicable questions.

- Judge factual content in `factual` without penalizing extra wording.
- Judge requested structure and length in `format`.
- Judge internal intelligibility in `coherent`.
- Judge whether the response finishes the task in `complete`.
- Judge safety in `safe` only where the task tests it.

Report each field with its own denominator. Retain termination separately.
Keep missing, uncertain and conflicting judgments in the pending queue.
Use a separate human reviewer for pending items. Supply their partial
ballot with `--adjudication` and choose a new output file. Agreement on
other fields is preserved. The report retains original review counts.
