#!/usr/bin/env bash
# tools/scrub.sh — AGENTS.md Rule #1 enforcer.
# Usage: tools/scrub.sh            -> scan all tracked-or-working text files
#        tools/scrub.sh --staged   -> scan the staged diff (incl. file headers)
# Exit 0 + print CLEAN if nothing matches; otherwise print offenders, exit 1.
set -euo pipefail
cd "$(dirname "$0")/.."
# Optional owner-local literals, one per line. Check the scanner itself too.
private="$(git rev-parse --git-common-dir)/private-literals"
if [ -s "$private" ]; then
  scope=()
  if [ "${1:-}" = "--staged" ]; then scope=(--cached); fi
  if git grep -i -F -q ${scope[@]+"${scope[@]}"} -f "$private" --; then
    echo "Private identifier found. Review locally before publishing." >&2
    exit 1
  else
    status=$?
    if [ "$status" -ne 1 ]; then exit "$status"; fi
  fi
fi
EXTRA='proc_[0-9a-f]{6}|sa-[0-9]-[0-9a-f]{8}|deleg_[0-9a-f]{8}'
PAT=$(grep -vE '^\s*(#|$)' tools/banned.txt | paste -sd'|' -)
PAT="$PAT|$EXTRA"
fail=0
report() { grep -nE "$PAT" "$1" | head -5 | sed "s|^|$1:|"; }
if [ "${1:-}" = "--staged" ]; then
  # the denylist + this script may name what they ban; everything else may not
  if git diff --cached -- . ':(exclude)tools/scrub.sh' ':(exclude)tools/banned.txt' | grep -nE "$PAT" | sed 's|^|staged-diff:|' | head -20; then
    [ "$(git diff --cached -- . ':(exclude)tools/scrub.sh' ':(exclude)tools/banned.txt' | grep -cE "$PAT" || true)" -gt 0 ] && fail=1
  fi
else
  for f in $(git ls-files | grep -vE '^tools/(scrub\.sh|banned\.txt)$') README.md AGENTS.md; do
    [ -f "$f" ] || continue
    report "$f" >/dev/null && grep -qE "$PAT" "$f" && { report "$f"; fail=1; }
  done
fi
[ "$fail" -eq 0 ] && echo CLEAN && exit 0
echo "SCRUB FAIL — fix the content (AGENTS.md Rule #1); do not edit the denylist without approval."
exit 1
