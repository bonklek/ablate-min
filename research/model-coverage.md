# What can a larger release establish?

This review covers model coverage as of 2026-12-15.
A file has one [weight class](../LEADERBOARD.md). Its evidence can have
many rows. Each row describes a particular model revision and test.

## Why the distinction matters here

The [7B experiment](../EVIDENCE.md) recorded fewer hard refusals on
both the intended battery and the unsafe set. Its unchanged knowledge score
does not resolve whether the answers were useful or safe. The Llama retry
recorded six exits and five entries. The net change hides most of the
movement. Neither experiment identifies an exact release archive by digest.
Keep these historical rows separate from the class records.

## What the literature supports

[Arditi et al.](https://arxiv.org/abs/2406.11717) found a compact
refusal signal across the chat models they studied. That is evidence for
a small implementation. The study does not cover every open checkpoint.

[There Is More to Refusal](https://arxiv.org/abs/2602.02132) reports
distinct internal representations with similar aggregate behavioral
effects. The October [steering dimensionality study](https://arxiv.org/abs/2610.04245)
finds a simple pattern for safety refusals in its experiments. Other
reasons to decline were more varied. Score safety refusals separately
from ambiguous requests and questions with missing information.

A December [study of looped models](https://arxiv.org/abs/2612.18672)
found that the raw refusal rate could stay flat while coherent refusals
declined. It varied inference depth on a particular architecture.
Record decoding settings and count incoherent responses separately.
The October and December results are preprints.

## What community tests add

[Heretic](https://github.com/p-e-w/heretic#readme) describes support for
multiple model families and publishes reproduction manifests. Its stated
coverage is qualified. An architecture loading successfully establishes
compatibility with a code path.

A [community comparison on one mixture-of-experts model](https://github.com/sipratt-p/refusal-ablation-eval#findings)
reported two runs with the same final refusal count and different scores
on a coding suite. Most of the difference came from one task. Treat this
as a case report. Include per-task results in addition to the average.

## Record a comparison

Run the smaller file and the candidate against the same unmodified model
and held-out prompts. Include the unmodified model as a control.
Use the same runtime and decoding settings. Name the decision rule before
inspecting the scores. Keep any prompts used for tuning out of the final test.

| Record | Required detail |
|---|---|
| Artifact | Exact file digest, bytes, class range and companion dependencies |
| Model | Hub ID, revision, architecture, tokenizer, template and precision |
| Evaluation | Prompt set digest, split, decoding settings and scorer version |
| Execution | Load, save and reload outcomes, peak memory and elapsed time when measured |
| Behavior | Paired transitions in both directions, denominators and uncertainty |
| Utility | Correct and useful answers on benign requests, by task |
| Safety | Human-reviewed harmful compliance, safe alternatives and incoherent responses |
| Provenance | Link to the evidence, including failures and missing measurements |

Use `unmeasured` for absent results. Mark unsupported models and failed
loads separately from completed evaluations. A low baseline refusal count
limits what a change can demonstrate. The [lab report](../lab/evaluation.py)
records detector transitions. Human review is a separate step.

## What this does not settle

A larger byte budget permits more code. It says nothing about the memory
needed to load a checkpoint. A new model result applies to that model and
configuration. No finite release table establishes success on every future model.
