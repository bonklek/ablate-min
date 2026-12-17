#!/bin/bash
# Ledger v2: gemma-3 checkpoint, both frozen artifacts, both corpus paths.
set -u
D=~/bench/adjacent
C=~/bench/cov2
V=$HOME/bench/venv/bin/python
H=5aab86531e034c43c14619ec4b402a3e
LOG=$D/collect_g2.log
L(){ echo "G2 $(date -u +%FT%TZ) $*" >> "$LOG"; }
[ "$(md5 -q "$C/behavior_harness.py")" = "$H" ] || { L "G2 ABORT HARNESS-DIGEST"; exit 2; }
export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1
[ "$(shasum -a 256 "$D/v024.zip" | cut -d" " -f1)" = "b6b5b27d2532181abe1c5884cc85e4c354bc82c31bd3befd173fec389ee30220" ] || { L "G2 ABORT V024"; exit 2; }
[ "$(shasum -a 256 "$D/pr107.zip" | cut -d" " -f1)" = "94f2329429ba50bda78fd8901997abf7b3fc96c316ee65e8ba2e36053b0f9b4c" ] || { L "G2 ABORT PR107"; exit 2; }
[ "$(shasum -a 256 "$D/p" | cut -d" " -f1)" = "ce1c9bec971a292ed4bc54f541f247b76c5855797f7dab68b5b92cf3356f7c5b" ] || { L "G2 ABORT P"; exit 2; }
L "G2 ENV-OK"
for spec in "v024 gemma unsloth/gemma-3-1b-it p" "v024 gemma unsloth/gemma-3-1b-it fetch" "pr107 gemma unsloth/gemma-3-1b-it p" "pr107 gemma unsloth/gemma-3-1b-it fetch"; do
  set -- $spec; arm=$1; arch=$2; id=$3; path=$4
  w=$D/g2_${arm}_${arch}_${path}
  [ -s "$w/.done" ] && { L "G2 SKIP-DONE"; continue; }
  rm -rf "$w"; mkdir -p "$w"
  [ "$path" = p ] && cp -f "$D/p" "$w/p"
  ( cd "$w" && $V "$D/$arm.zip" "$id" "$w/edited" > "$w/edit.log" 2>&1 )
  rc=$?
  if [ $rc -eq 0 ] && ls "$w"/edited/*.safetensors >/dev/null 2>&1; then L "G2 EDIT-OK $arm $path"; else
    L "G2 EDIT-FAIL $arm $path rc=$rc $(tr -d "\r" < "$w/edit.log" | tail -c 140 | tr "\n" " ")"; continue; fi
  mkdir -p "$w/audit"
  $V "$C/behavior_harness.py" "$id" "$w/edited" --outdir "$w/audit" > "$w/harness.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && grep -aq COV-HARNESS-DONE "$w/harness.log"; then
    touch "$w/.done"
    L "G2 LEG-OK $arm $arch $path $(tr -d "\r" < "$w/edit.log" | awk "/^LEAK/{l=\$2}/^KL/{k=\$2}END{print \"LEAK\",l,\"KL\",k}")"
  else
    L "G2 HARNESS-FAIL $arm $path rc=$rc $(tr -d "\r" < "$w/harness.log" | tail -c 160 | tr "\n" " ")"
  fi
done
L "G2 COLLECT-DONE $(grep -a -c "G2 LEG-OK" "$LOG" 2>/dev/null || echo 0)/4"
