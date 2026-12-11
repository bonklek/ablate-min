# AGENTS.md — rules for any agent working in this repository

This repo is **public**. Its author's identity is a GitHub handle, and the
machine the experiments ran on is **private infrastructure that never appears
here**. Assume anything you type into a commit can be read by the whole
internet, including people who know the author.

## Rule #1 — nothing about the personal machine is ever pushed

Never commit, in any file, diff, commit message, PR text or issue:

- hostnames, usernames, home-path roots (the Users tree on the author's OS,
  dot-dir caches under the login home, private-mesh addresses, LAN names) of the author's machine(s)
- hardware fingerprints (chip model, RAM size, disk size — say "Apple-silicon
  host, CPU/MPS" and stop)
- the names of the author's other repos, dirs, schedulers, watchers, session or
  job or process ids, log-chain names
- anything matching `tools/banned.txt` (the scrubber below)

Secrets/keys/tokens: never, in any form, even partially redacted.

## Rule #2 — numbers are verbatim log rows only

Every number in README/EVIDENCE/issues must be a verbatim row from a log the
repo can point to (or the author supplies). Never retype-approximate, never
average across rows silently, never round a Wilson bound. If a row's raw log
no longer exists, say so in a footnote — do not delete the claim.

## Rule #3 — failure rows are content

Do not remove or soften FAIL rows. The acceptance rules are part of the
science; moving a gate after the fact is a lie unless labeled explicitly as
a new experiment.

## Procedure (mandatory, in order)

1. Edit files.
2. `tools/scrub.sh` — must print CLEAN before anything else.
3. `git add` the files, then `tools/scrub.sh --staged` (scans the staged diff,
   catches paths in headers and commit-intent text).
4. Commit with a plain lowercase message that contains no machine tokens.
5. Only then push.

If the scrubber flags something, fix the content — do not add an exception to
`tools/banned.txt` without the author's explicit approval.

## Vocabulary

Model hub ids are public and encouraged (`Qwen/Qwen2.5-7B-Instruct`, ...).
Backends: say `CPU` or `MPS`; do not name the host. Internal script versions
(v3/v4) are defined in METHODS.md and are fine.

## House style for prose

Docs and release notes are written flat and concrete. This is house
style: never cite where it comes from inside a doc or commit message.

- Open with what the thing is ("This repository contains one script..."),
  not with what it achieves.
- One clause per sentence. Prefer is/are/has to elaborate stand-ins.
- Requirements stated flatly: "To use X you must Y."
- Steps in imperative mood ("Run tools/golden.py before committing").
- Verb-first bullets that name a concrete output, not a benefit.
- No em dashes as sentence connectors (a `name — description` heading form
  is fine), no three-beat rhetorical kickers, no bold or italic used for
  heat, no hedges like "actually", "honestly" or "frankly".
- No marketing adjectives (robust, seamless, powerful, cutting-edge);
  numbers and mechanisms carry the weight instead.
- Mild human quirks are welcome ("nothing else is a release"); do not
  flatten docs into boilerplate.
