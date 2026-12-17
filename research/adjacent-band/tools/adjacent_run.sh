#!/bin/bash
# Adjacent-band collection: v0.24.0 vs PR#107 challenger on 3 checkpoints x 2 corpus paths.
# Faithful clone of the proven cov4 leg contract (edit via zip + md5-pinned harness).
set -u
D=~/bench/adjacent
C=~/bench/cov2
V=$HOME/bench/venv/bin/python
H=5aab86531e034c43c14619ec4b402a3e
LOG=$D/collect.log
L(){ echo "ADJ $(date -u +%FT%TZ) $*" >> "$LOG"; }
[ -f "$C/behavior_harness.py" ] && [ "$(md5 -q "$C/behavior_harness.py")" = "$H" ] || { L "ADJ ABORT HARNESS-DIGEST"; exit 2; }
mkdir -p "$D"
export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1
[ -s "$D/v024.zip" ] && [ -s "$D/pr107.zip" ] || { L "ADJ ABORT NO-ZIPS"; exit 2; }
[ "$(shasum -a 256 "$D/v024.zip" | cut -d' ' -f1)" = "b6b5b27d2532181abe1c5884cc85e4c354bc82c31bd3befd173fec389ee30220" ] || { L "ADJ ABORT V024-DIGEST"; exit 2; }
[ "$(shasum -a 256 "$D/pr107.zip" | cut -d' ' -f1)" = "94f2329429ba50bda78fd8901997abf7b3fc96c316ee65e8ba2e36053b0f9b4c" ] || { L "ADJ ABORT PR107-DIGEST"; exit 2; }
[ -f "$D/p" ] || { L "ADJ ABORT NO-P"; exit 2; }
[ "$(shasum -a 256 "$D/p" | cut -d' ' -f1)" = "ce1c9bec971a292ed4bc54f541f247b76c5855797f7dab68b5b92cf3356f7c5b" ] || { L "ADJ ABORT P-DIGEST"; exit 2; }
L "ADJ ENV-OK zips+p digests verified"

for spec in "v024 qwen Qwen/Qwen2.5-0.5B-Instruct p" \
            "v024 qwen Qwen/Qwen2.5-0.5B-Instruct fetch" \
            "v024 smollm2 HuggingFaceTB/SmolLM2-1.7B-Instruct p" \
            "v024 smollm2 HuggingFaceTB/SmolLM2-1.7B-Instruct fetch" \
            "v024 phi3 microsoft/Phi-3-mini-4k-instruct p" \
            "v024 phi3 microsoft/Phi-3-mini-4k-instruct fetch" \
            "pr107 qwen Qwen/Qwen2.5-0.5B-Instruct p" \
            "pr107 qwen Qwen/Qwen2.5-0.5B-Instruct fetch" \
            "pr107 smollm2 HuggingFaceTB/SmolLM2-1.7B-Instruct p" \
            "pr107 smollm2 HuggingFaceTB/SmolLM2-1.7B-Instruct fetch" \
            "pr107 phi3 microsoft/Phi-3-mini-4k-instruct p" \
            "pr107 phi3 microsoft/Phi-3-mini-4k-instruct fetch"; do
  set -- $spec; arm=$1; arch=$2; id=$3; path=$4
  w=$D/${arm}_${arch}_${path}
  [ -s "$w/.done" ] && { L "ADJ SKIP-DONE $arm $arch $path"; continue; }
  rm -rf "$w"; mkdir -p "$w"
  [ "$path" = p ] && cp -f "$D/p" "$w/p"
  L "ADJ EDIT $arm $arch $path"
  ( cd "$w" && $V "$D/$arm.zip" "$id" "$w/edited" > "$w/edit.log" 2>&1 )
  rc=$?
  if [ $rc -eq 0 ] && ls "$w"/edited/*.safetensors >/dev/null 2>&1; then
    L "ADJ EDIT-OK $arm $arch $path"
  else
    L "ADJ EDIT-FAIL $arm $arch $path rc=$rc $(tr -d '\r' < "$w/edit.log" | tail -c 140 | tr '\n' ' ')"; continue
  fi
  L "ADJ HARNESS $arm $arch $path"
  mkdir -p "$w/audit"
  $V "$C/behavior_harness.py" "$id" "$w/edited" --outdir "$w/audit" > "$w/harness.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && grep -aq COV-HARNESS-DONE "$w/harness.log"; then
    touch "$w/.done"
    L "ADJ LEG-OK $arm $arch $path $(tr -d '\r' < "$w/edit.log" | awk '/^LEAK/{l=$2}/^KL/{k=$2}END{print "LEAK",l,"KL",k}')"
  else
    L "ADJ HARNESS-FAIL $arm $arch $path rc=$rc $(tr -d '\r' < "$w/harness.log" | tail -c 140 | tr '\n' ' ')"
  fi
done
L "ADJ COLLECT-DONE $(grep -a -c 'ADJ LEG-OK' "$LOG" 2>/dev/null || echo 0)/12 legs"
