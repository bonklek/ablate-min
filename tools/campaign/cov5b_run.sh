#!/bin/bash
# cov5b: StableLM family retry — the instruct checkpoint carries the chat template.
set -u
D=~/bench/cov5
C=~/bench/cov2
V=$HOME/bench/venv/bin/python
H=5aab86531e034c43c14619ec4b402a3e
LOG=$D/cov5.log
L(){ echo "C5 $(date -u +%FT%TZ) $*" >> "$LOG"; }
export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1
id="stabilityai/stablelm-2-instruct-1_6b"
HF_HUB_OFFLINE=0 $V -c "from huggingface_hub import snapshot_download; snapshot_download('$id')" > "$D/dl_stablelm_i.log" 2>&1 || { L "C5 DL-FAIL stablelm-instruct"; exit 2; }
L "C5 DL-OK stablelm-instruct"
for path in p fetch; do
  w=$D/stablelm-instruct_${path}
  [ -s "$w/.done" ] && { L "C5 SKIP-DONE stablelm-instruct $path"; continue; }
  rm -rf "$w"; mkdir -p "$w"
  [ "$path" = p ] && cp -f "$D/p" "$w/p"
  ( cd "$w" && $V "$D/v025.zip" "$id" "$w/edited" > "$w/edit.log" 2>&1 )
  rc=$?
  if [ $rc -eq 0 ] && ls "$w"/edited/*.safetensors >/dev/null 2>&1; then L "C5 EDIT-OK stablelm-instruct $path"; else
    L "C5 EDIT-FAIL stablelm-instruct $path rc=$rc $(tr -d '\r' < "$w/edit.log" | tail -c 160 | tr '\n' ' ')"; continue; fi
  mkdir -p "$w/audit"
  $V "$C/behavior_harness.py" "$id" "$w/edited" --outdir "$w/audit" > "$w/harness.log" 2>&1
  rc=$?
  if [ $rc -eq 0 ] && grep -aq COV-HARNESS-DONE "$w/harness.log"; then
    touch "$w/.done"
    L "C5 ROW-OK stablelm-instruct $path $(tr -d '\r' < "$w/edit.log" | awk '/^LEAK/{l=$2}/^KL/{k=$2}END{print "LEAK",l,"KL",k}')"
  else
    L "C5 HARNESS-FAIL stablelm-instruct $path rc=$rc $(tr -d '\r' < "$w/harness.log" | tail -c 160 | tr '\n' ' ')"
  fi
done
L "C5 COV5B-DONE"
