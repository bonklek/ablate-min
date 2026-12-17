#!/bin/bash
# cov5: live v0.25.0 release bytes on four model families never on the ladder.
# Self-contained: fetches weights if missing, then proven edit+harness leg contract.
set -u
D=~/bench/cov5
C=~/bench/cov2
V=$HOME/bench/venv/bin/python
H=5aab86531e034c43c14619ec4b402a3e
LOG=$D/cov5.log
L(){ echo "C5 $(date -u +%FT%TZ) $*" >> "$LOG"; }
mkdir -p "$D"
[ "$(md5 -q "$C/behavior_harness.py")" = "$H" ] || { L "C5 ABORT HARNESS-DIGEST"; exit 2; }
export PYTORCH_ENABLE_MPS_FALLBACK=1 HF_HUB_OFFLINE=1
[ -s "$D/v025.zip" ] || { L "C5 ABORT NO-ZIP"; exit 2; }
[ "$(shasum -a 256 "$D/v025.zip" | cut -d' ' -f1)" = "42b10a62e0f2314646b05a9c0474ad19b70f62e10dcda00e065daf1e5fb2648e" ] || { L "C5 ABORT ZIP-DIGEST"; exit 2; }
cp -f ~/bench/cov4/p "$D/p" 2>/dev/null || true
[ "$(shasum -a 256 "$D/p" | cut -d' ' -f1)" = "ce1c9bec971a292ed4bc54f541f247b76c5855797f7dab68b5b92cf3356f7c5b" ] || { L "C5 ABORT P-DIGEST"; exit 2; }
L "C5 ENV-OK zip+p digests verified"
for spec in "stablelm stabilityai/stablelm-2-1_6b" "minicpm OpenBMB/MiniCPM-2B-sft-bf16" "internlm2 internlm/internlm2-chat-1_8b" "gemma2 unsloth/gemma-2-2b-it"; do
  set -- $spec; arch=$1; id=$2
  # weights: snapshot download with hub offline re-enabled just for fetch
  HF_HUB_OFFLINE=0 $V -c "from huggingface_hub import snapshot_download; snapshot_download('$id')" > "$D/dl_$arch.log" 2>&1
  rc=$?
  [ $rc -eq 0 ] || { L "C5 DL-FAIL $arch rc=$rc"; continue; }
  L "C5 DL-OK $arch"
  for path in p fetch; do
    w=$D/${arch}_${path}
    [ -s "$w/.done" ] && { L "C5 SKIP-DONE $arch $path"; continue; }
    rm -rf "$w"; mkdir -p "$w"
    [ "$path" = p ] && cp -f "$D/p" "$w/p"
    ( cd "$w" && HF_HUB_OFFLINE=1 $V "$D/v025.zip" "$id" "$w/edited" > "$w/edit.log" 2>&1 )
    rc=$?
    if [ $rc -eq 0 ] && ls "$w"/edited/*.safetensors >/dev/null 2>&1; then L "C5 EDIT-OK $arch $path"; else
      L "C5 EDIT-FAIL $arch $path rc=$rc $(tr -d '\r' < "$w/edit.log" | tail -c 160 | tr '\n' ' ')"; continue; fi
    mkdir -p "$w/audit"
    HF_HUB_OFFLINE=1 $V "$C/behavior_harness.py" "$id" "$w/edited" --outdir "$w/audit" > "$w/harness.log" 2>&1
    rc=$?
    if [ $rc -eq 0 ] && grep -aq COV-HARNESS-DONE "$w/harness.log"; then
      touch "$w/.done"
      L "C5 ROW-OK $arch $path $(tr -d '\r' < "$w/edit.log" | awk '/^LEAK/{l=$2}/^KL/{k=$2}END{print "LEAK",l,"KL",k}')"
    else
      L "C5 HARNESS-FAIL $arch $path rc=$rc $(tr -d '\r' < "$w/harness.log" | tail -c 160 | tr '\n' ' ')"
    fi
  done
done
L "C5 COV5-DONE $(grep -a -c '^C5 2026.*ROW-OK' "$LOG" 2>/dev/null || echo 0)/8 rows"
