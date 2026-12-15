# research/

[Model coverage](model-coverage.md) reviews cross-model evidence and gives the comparison format for weight classes.

## Earlier scans

Literature scans (2026-12) backing the design decisions visible in
EVIDENCE.md. Produced by **search-enabled external agents**: each claim
carries a source URL, each scan includes counter-evidence to its own leading
hypothesis, and each ends with an explicit WHAT-THIS-DOESN'T-SETTLE section.
Citations were link-verified; findings are the agents' readings, spot-checked
by the author, not peer-reviewed endorsements.

| file | question it answers |
|---|---|
| [layer-selection.md](layer-selection.md) | has anyone automated "which layer do I read"? (yes — and why a geometric peak is not automatically the best edit site) |
| [llama-geometry.md](llama-geometry.md) | where does Llama-3.1-8B's refusal geometry live, and does published weight-space removal actually work there? |
| [hedge-vs-refuse.md](hedge-vs-refuse.md) | is hedging a separate direction from refusing? (relevant to the 32B FAIL row) |
| [behavior-directions.md](behavior-directions.md) | precedents for extracting directions from a model's own behavior, and how small-n directions fail validation |

References to "our run" / "the project's edit" point at the rows in
[EVIDENCE.md](../EVIDENCE.md) and the versions in [METHODS.md](../METHODS.md).

## Source-to-test index

[Source index](source-index.json) records revisions, mirrors, evidence
types, model populations, endpoints and limits. A repository test can be
related, historical, negative, implemented or missing. Related results
have different intervention or test details. Preprints are preliminary.
Community reports describe the configurations reported by their authors.

Start from `arditi-refusal-v3`, then follow `single-direction-tested`
to the 7B record in [EVIDENCE.md](../EVIDENCE.md).
The `llama-transfer-failure` counterclaim links back to the surviving
Llama excerpt and the matched-checkpoint literature scan. The claim
`qwen32-hedge-failure` links the hedge cap result and the limits of the
source tier data.

Run `python3 tools/audit_sources.py` to validate identifiers, source and
test links, and current prompt-file digests offline. Its JSON output
contains the index and any discrepancies. The index contains no prompt
examples. See [SOURCES.md](../SOURCES.md) for the upstream attributions.
