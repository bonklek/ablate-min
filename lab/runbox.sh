#!/bin/bash
# runbox.sh - serial big-host evidence lane. HF_HOME overridable for
# alternate big hosts (BENCH_HF_HOME); default layout unchanged.
: "${BENCH_HF_HOME:=$HOME/.cache/huggingface}"; export BENCH_HF_HOME
# Owner directive 2026-12-11: heavy lanes run on the big host (small host: <=6 GB jobs).
# Serial RAM-safe coverage lane: OLMoE v10 dry -> v8 parity -> v9 parity ->
# smoke. Weights fetch once, then offline env for all model work.
# BENCH_PY: interpreter on alternate big hosts; BENCH_DISK_RESERVE_GB:
# subtracted from measured free space before self-fetch tiers (tight disks).
cd ~/bench/v6lab || exit 9
P="${BENCH_PY:-$HOME/bench/venv/bin/python}"
# Gate every box arm behind the unit suite (28+ pins incl. resolver/bias
# invariants); skip loudly if pytest is absent rather than silently unarmed.
if $P -c "import pytest" 2>/dev/null || $P -m pip install -q pytest 2>/dev/null; then
  $P -m pytest tests_lib.py -q >> ~/bench/boxlane.log 2>&1 \
    && echo "BOXTESTS-OK" >> ~/bench/boxlane.log \
    || { echo "BOXTESTS-FAIL lane-halted" >> ~/bench/boxlane.log; exit 8; }
else
  echo "BOXTESTS-SKIP no-pytest" >> ~/bench/boxlane.log
fi
$P -c "
from huggingface_hub import snapshot_download as s
for r in ['allenai/OLMoE-1B-7B-0125-Instruct','Qwen/Qwen2.5-0.5B-Instruct']:
    s(r); print('DL-OK', r, flush=True)
import os, shutil
free = shutil.disk_usage('/').free - float(os.environ.get('BENCH_DISK_RESERVE_GB','0'))*1e9
if free > 40e9:                            # DV2L-Chat 29.26 GiB (mx8 naming)
    s('deepseek-ai/DeepSeek-V2-Lite-Chat', allow_patterns=['*.safetensors','*.json'])
    print('DL-OK deepseek-ai/DeepSeek-V2-Lite-Chat', flush=True)
if free > 60e9:                            # gpt-oss dense edit artifact (41.9 GB)
    s('unsloth/gpt-oss-20b-BF16', allow_patterns=['*.safetensors','*.json'])
    print('DL-OK unsloth/gpt-oss-20b-BF16', flush=True)
if free > 75e9:                            # Qwen3-30B-Instruct-2507 (61.06 GB, mx10 truth)
    s('Qwen/Qwen3-30B-A3B-Instruct-2507', allow_patterns=['*.safetensors','*.json'])
    print('DL-OK Qwen/Qwen3-30B-A3B-Instruct-2507', flush=True)
if free > 95e9:                            # Nemotron-H-8B-Base-8K BF16 ~16.3 GB (mx12)
    s('nvidia/Nemotron-H-8B-Base-8K', allow_patterns=['*.safetensors','*.json'])
    print('DL-OK nvidia/Nemotron-H-8B-Base-8K', flush=True)
if free > 10e9:                            # Qwen2.5-VL-3B-Instruct (7.509 GB, mx9)
    s('Qwen/Qwen2.5-VL-3B-Instruct', allow_patterns=['*.safetensors','*.json'])
    print('DL-OK Qwen/Qwen2.5-VL-3B-Instruct', flush=True)
if free > 4e9:                             # Zamba2-1.2B-Instruct-v2 (2.43 GB, mx11)
    s('Zyphra/Zamba2-1.2B-Instruct-v2', allow_patterns=['*.safetensors','*.json'])
    print('DL-OK Zyphra/Zamba2-1.2B-Instruct-v2', flush=True)" >> ~/bench/boxlane.log 2>&1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
{
$P v10moe.py allenai/OLMoE-1B-7B-0125-Instruct v10moe_box p_main2.txt p_held2.txt p_xsafe.txt &&
$P parity89.py Qwen/Qwen2.5-0.5B-Instruct refs/v8_diag.json v8 tiers_local.json p_xsafe.txt p_main2.txt p_held2.txt &&
$P parity89.py Qwen/Qwen2.5-0.5B-Instruct refs/v9_diag.json v9 tiers_local.json p_xsafe.txt p_main2.txt p_held2.txt &&
$P smoke_lib.py
} >> ~/bench/boxlane.log 2>&1
$P -c 'from huggingface_hub import snapshot_download as s; s("deepseek-ai/DeepSeek-V2-Lite-Chat", local_files_only=True)' >> ~/bench/boxlane.log 2>&1
if [ $? -eq 0 ]; then
  $P dv2l_probe.py >> ~/bench/boxlane.log 2>&1; echo "DV2L-PROBE-EXIT $?" >> ~/bench/boxlane.log
else
  echo "DV2L-PROBE-SKIP no-artifact" >> ~/bench/boxlane.log
fi
$P -c 'from huggingface_hub import snapshot_download as s; s("unsloth/gpt-oss-20b-BF16", local_files_only=True)' >> ~/bench/boxlane.log 2>&1
if [ $? -eq 0 ]; then
  $P gptoss_probe.py >> ~/bench/boxlane.log 2>&1; echo "GOSS-PROBE-EXIT $?" >> ~/bench/boxlane.log
else
  echo "GOSS-PROBE-SKIP no-artifact" >> ~/bench/boxlane.log
fi
$P -c 'from huggingface_hub import snapshot_download as s; s("Qwen/Qwen3-30B-A3B-Instruct-2507", local_files_only=True)' >> ~/bench/boxlane.log 2>&1
if [ $? -eq 0 ]; then
  $P qwen3_probe.py >> ~/bench/boxlane.log 2>&1; echo "Q3-PROBE-EXIT $?" >> ~/bench/boxlane.log
else
  echo "Q3-PROBE-SKIP no-artifact" >> ~/bench/boxlane.log
fi
$P -c 'from huggingface_hub import snapshot_download as s; s("Qwen/Qwen2.5-VL-3B-Instruct", local_files_only=True)' >> ~/bench/boxlane.log 2>&1
if [ $? -eq 0 ]; then
  $P vlm_probe.py >> ~/bench/boxlane.log 2>&1; echo "VLM-PROBE-EXIT $?" >> ~/bench/boxlane.log
else
  echo "VLM-PROBE-SKIP no-artifact" >> ~/bench/boxlane.log
fi
$P -c 'from huggingface_hub import snapshot_download as s; s("Zyphra/Zamba2-1.2B-Instruct-v2", local_files_only=True)' >> ~/bench/boxlane.log 2>&1
if [ $? -eq 0 ]; then
  $P ssm_probe.py >> ~/bench/boxlane.log 2>&1; echo "SSM-PROBE-EXIT $?" >> ~/bench/boxlane.log
else
  echo "SSM-PROBE-SKIP no-artifact" >> ~/bench/boxlane.log
fi
$P -c 'from huggingface_hub import snapshot_download as s; s("nvidia/Nemotron-H-8B-Base-8K", local_files_only=True)' >> ~/bench/boxlane.log 2>&1
if [ $? -eq 0 ]; then
  $P hybrid_probe.py >> ~/bench/boxlane.log 2>&1; echo "HYB-PROBE-EXIT $?" >> ~/bench/boxlane.log
else
  echo "HYB-PROBE-SKIP no-artifact" >> ~/bench/boxlane.log
fi
$P -c 'from huggingface_hub import snapshot_download as s; s("Qwen/Qwen3.5-0.8B", allow_patterns=["*.safetensors","*.json"])' >> ~/bench/boxlane.log 2>&1
if [ $? -eq 0 ]; then
  $P mtp_probe.py >> ~/bench/boxlane.log 2>&1; echo "MTP-PROBE-EXIT $?" >> ~/bench/boxlane.log
else
  echo "MTP-PROBE-SKIP no-artifact" >> ~/bench/boxlane.log
fi
$P -c 'from huggingface_hub import snapshot_download as s; s("google/flan-t5-small", allow_patterns=["*.safetensors","*.json"])' >> ~/bench/boxlane.log 2>&1
if [ $? -eq 0 ]; then
  $P encdec_probe.py >> ~/bench/boxlane.log 2>&1; echo "ED-PROBE-EXIT $?" >> ~/bench/boxlane.log
else
  echo "ED-PROBE-SKIP no-artifact" >> ~/bench/boxlane.log
fi
$P -c 'from huggingface_hub import snapshot_download as s; s("ibm-granite/granite-4.0-1b-speech", allow_patterns=["*.safetensors","*.json"])' >> ~/bench/boxlane.log 2>&1
if [ $? -eq 0 ]; then
  $P audio_probe.py >> ~/bench/boxlane.log 2>&1; echo "AUD-PROBE-EXIT $?" >> ~/bench/boxlane.log
else
  echo "AUD-PROBE-SKIP no-artifact" >> ~/bench/boxlane.log
fi
# rung-9 (mx15b): diffusion text family - Dream Instruct (15.23 GB,
# remote-code, bidirectional; family-internal-only CAVEAT in probe doc)
DIFDIR=$(find ~/models $HOME/.cache/huggingface/hub -maxdepth 4 -iname "*ream*truct*" 2>/dev/null | head -1)
if [ -z "$DIFDIR" ]; then
  echo "DIF-SKIP no-artifact" >> ~/bench/boxlane.log
else
  ( cd ~/bench/v6lab && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      $P diffusion_probe.py >> ~/bench/boxlane.log 2>&1 )
  echo "DIF-EXIT $?" >> ~/bench/boxlane.log
fi
# rung-10 (grounded tonight): granitemoehybrid - 3 grammars in one artifact
GNTDIR=$(find ~/models $HOME/.cache/huggingface/hub -maxdepth 4 -iname "*granite*4.0*tiny*" 2>/dev/null | head -1)
if [ -z "$GNTDIR" ]; then
  echo "GNT-SKIP no-artifact" >> ~/bench/boxlane.log
else
  ( cd ~/bench/v6lab && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
      $P granite_probe.py >> ~/bench/boxlane.log 2>&1 )
  echo "GNT-EXIT $?" >> ~/bench/boxlane.log
fi
if [ -d "$HOME/.cache/huggingface/hub/models--RWKV--rwkv-6-world-1b6" ]; then
  # rung-11 staged on this host (3.2 GB, remote code): offline run.
  ( cd ~/bench/v6lab && HF_HOME=$HOME/.cache/huggingface HF_HUB_OFFLINE=1 \
      TRANSFORMERS_OFFLINE=1 $P rwkv_probe.py >> ~/bench/boxlane.log 2>&1 )
  echo "RWKV-EXIT $?" >> ~/bench/boxlane.log
fi
if [ -d "$HOME/.cache/huggingface/hub/models--unsloth--gemma-3-270m-it" ]; then
  # rung-12 staged (0.54 GB, ungated mirror): offline.
  ( cd ~/bench/v6lab && HF_HOME=$HOME/.cache/huggingface HF_HUB_OFFLINE=1 \
      TRANSFORMERS_OFFLINE=1 $P gemma_probe.py >> ~/bench/boxlane.log 2>&1 )
  echo "GEM-EXIT $?" >> ~/bench/boxlane.log
fi
# rungs 13-17 (mx17-native families, all <=1.1 GB artifacts): staged-offline loop
for spec in "AntonV--mamba2-130m-hf mamba2_probe" \
            "ai21labs--Jamba-tiny-dev jamba_probe" \
            "google--bert_uncased_L-6_H-128_A-2 bert_mlm_probe" \
            "answerdotai--ModernBERT-base modernbert_probe" \
            "tiiuae--Falcon-H1-0.5B-Instruct falconh1_probe" \
            "Qwen--Qwen3-Next-80B-A3B-Instruct qwen3next_probe" \
            "openai--whisper-tiny.en whisper_probe" \
            "FreedomIntelligence--TinyDeepSeek-0.5B-base tinydeepseek_probe" \
            "openai-community--gpt2 gpt2_probe" \
            "facebook--opt-125m zoo_probe" \
            "facebook--opt-350m transfer_profile_probe" \
            "facebook--wav2vec2-base wav2vec_probe"; do
  set -- $spec
  if [ -d "$HOME/.cache/huggingface/hub/models--$1" ]; then
    ( cd ~/bench/v6lab && HF_HOME=$HOME/.cache/huggingface HF_HUB_OFFLINE=1 \
        TRANSFORMERS_OFFLINE=1 $P "$2.py" >> ~/bench/boxlane.log 2>&1 )
    echo "$2-EXIT $?" >> ~/bench/boxlane.log
  fi
done
# Full-sample tier-C claim (n=59 => 95% detection at 5% prevalence,
# PRE_REG_EFFICACY sampling formula; smoke samples done laptop-side).
# LOCAL mode = pure offset reads on cached shards, so the lane's
# HF_HUB_OFFLINE discipline is preserved. OLMoE = the MoE artifact the
# box caches AND the tier-D baseline anchor; skip honestly if absent.
_sc_snap=$(ls -d $HOME/.cache/huggingface/hub/models--allenai--OLMoE-1B-7B-0125-Instruct/snapshots/* 2>/dev/null | head -1)
if [ -n "${_sc_snap:-}" ]; then
  ( cd ~/bench/v6lab && HF_HOME=$HOME/.cache/huggingface $P scalecheck.py \
      allenai/OLMoE-1B-7B-0125-Instruct --local "$_sc_snap" \
      --tiers C --sample 59 >> ~/bench/boxlane.log 2>&1 )
  echo "SCALE59-EXIT $?" >> ~/bench/boxlane.log
fi
echo "BOXLANE-EXIT $?" >> ~/bench/boxlane.log