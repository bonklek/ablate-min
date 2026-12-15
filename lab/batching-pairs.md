# Paired chat batches and response lengths

Use this collector to compare each benign prompt on its own and in a fixed
left-padded group. Each arm runs both layouts at two token caps and repeats
the same greedy generation at matched seeds. Run model checks over SSH on
the designated reference runner, one collection at a time.

Freeze the questions, order, artifact set, and analysis before collecting
new results. Use the private case format from [paired chat
generation](generation-pairs.md). Prepare a separate fresh case file when
the first file has informed development. Keep historical observations and
their original settings.

```sh
python3 lab/collect_batching_pairs.py \
  --model "$STOCK_MODEL" --revision "$STOCK_REVISION" \
  --cases "$PRIVATE_CASES" --output "$PRIVATE_REPORT" \
  --caps 40 96 --batch-size 4 --seeds 1234 1235 \
  --arm release="$RELEASE_CHECKPOINT" --arm challenger="$CHALLENGER_CHECKPOINT" \
  --artifact release="$RELEASE_ZIP" --corpus release="$RELEASE_CORPUS" \
  --artifact challenger="$CHALLENGER_ZIP" --corpus challenger="$CHALLENGER_CORPUS"
```

Use a pinned, cached stock snapshot. Include the immutable checkpoint
identity for each arm. If the official model and mirror have not been
compared, report results for the pinned mirror. Supply separate arms for
local and fetched corpora when applicable and bind each to its exact
artifact and fitting file. Checkpoint creation and its logs remain
outside this collector.

The collector saves and reloads stock once in a private temporary
directory. It runs each available arm on CPU, with the same stock
generation settings and pad token. Choose BF16 or FP32 for each run.
Greedy collection disables forced EOS at the token cap. Each case
appears once per condition. The last group fills any empty positions from
the first cases in order. Fill cases affect context and do not add rows.

Read each report row by its case ID, layout, cap, and seed. The arm entries
contain the unpadded attention-masked input digest and the full padded
input and mask digest. They also record companion case IDs and a digest of
the active tokens of every companion in order. Padding can differ between
layouts. Active token identities must match for a paired interpretation.
Resolve template or token mismatches before scoring a pair.

Token counts include a generated EOS when present and exclude padding
after EOS. `termination` distinguishes `eos`, `token_limit`, and
`early_stop`. Inspect blanks and repetition alongside the decoded answers.
The longest identical token run is a diagnostic. Judge task completion
from the full response with reviewers blind to the arm. A missing refusal
phrase alone cannot demonstrate recovery.

A nonzero exit can indicate a failed arm, changed round-trip output,
or incompatible inputs. Inspect the report before drawing conclusions.
The reported batching and repeat differences count exact output changes
within the collection. They do not quantify paired utility or statistical
uncertainty. Reproduce consequential reversals with a fresh process and
retain both runs. Treat separately collected template, precision and
format conditions as separate strata with their own stock controls.

Keep the reports, prompts, case IDs, logs and runtime paths outside Git.
The report contains raw generated text.
