# Family holdout ledger

Reserve a family before selecting a candidate. Keep the SQLite file and all
input sheets in a private project directory outside Git. Set `umask 077`
before creating inputs. The ledger can use the same private database as
`split_manifest.reserve_holdout`. An existing database must be readable by
the owner alone.

## Private inputs

Supply the architecture inventory and historical evidence JSON from the
reviewed repository revision. Add a private roster with `schema: 1`,
`checkpoints`, and `historical`. Each checkpoint has these fields.

| Field | Value |
| --- | --- |
| `id` | Canonical checkpoint identifier |
| `aliases` | Equivalent names, including known public names |
| `families` | Reviewed family identifiers |
| `revision` | Known immutable model commit, or null for an unpinned historical checkpoint |
| `parents` | Canonical checkpoint identifiers or aliases of known parent models |
| `ancestry_complete` | Boolean confirmed by the lineage review |

Assign separate entries for derivatives and link them to their parent.
A shared family, parent, or revision joins related entries. Shared parents
join siblings even if the siblings have different distribution names.
Record the same revision for known mirrors and link quantizations to the
base checkpoint. Review ambiguous and unknown ancestry before reserving.

Map every historical row ID in `historical` to an object with
`checkpoints`, `prompt_groups`, and optional `normalized_prompts`. Map
architecture evidence rows through the inventory's model IDs and roster
aliases. A structural inspection counts as prior exposure. Track every
other inspected model and prompt source in the ledger through an exposure
receipt. Include private experiments and development work whose reports
are absent from the published evidence. An exposure receipt has the same
fields as a historical row mapping and a private `receipt` reference.
Record checkpoint-only or prompt-only receipts when applicable.

Use the exact `group_sha256` and `normalized_prompt_sha256` values from
the grouped prompt manifest. Give translations, rewrites and other
relatives the same group before freezing. Review coarse or incomplete
historical mappings before using the ledger. The ledger checks supplied
records and cannot discover omitted experiments or relatives.

Prepare a private plan with `family`, `checkpoint`, `protocol_sha256`,
`scorer_sha256`, `artifacts`, `prompt_groups` and `normalized_prompts`.
List the digest of every artifact in the fixed eligible set before selecting
among them. Use an immutable checkpoint revision and take all prompts from
the frozen holdout. The plan and receipt files contain private identifiers.

## Reserve and run

```sh
python3 lab/exposure_ledger.py --ledger "$LEDGER" expose "$RECEIPT"
python3 lab/exposure_ledger.py --ledger "$LEDGER" reserve \
  "$ROSTER" "$ARCHITECTURE" "$HISTORY" "$PLAN"
```

Copy the single salted commitment printed by `reserve` into the authorized
experiment record before candidate selection. Reuse the exact input sheets
and record their review privately. With the same input arguments, replace
`reserve` with `start` and append the commitment before launching any final
model checks. Use `--selected-artifact` for each evaluated artifact when
evaluating a subset of the reserved set. The committed `start` consumes
the final evaluation and records the selection. Use
`finish` with the commitment, run number, and `completed` or `failed`
after the attempt ends. Keep failed and interrupted attempts.

To reproduce a consumed run, invoke `start` with the same commitment and
inputs and artifact selection plus `--reproduction-note` pointing to a private file. Describe the
prior attempt and the reason for repeating. Record the result as a
reproduction. A changed artifact set, scorer, protocol, prompt group, or
lineage review requires a separate reservation.

Record newly discovered development exposure with `expose`. Run `audit`
with the corresponding locked inputs and commitment after adding a receipt.
A contaminated final result remains exploratory, including when the
exposure was discovered after completion. Retain its execution status.

Use `reveal` with the commitment and a new private output path once the
final has started. This writes the opening receipt with owner-only mode.
Keep the opening receipt and all raw identifiers private. Publish the
commitment alone in the authorized record.
