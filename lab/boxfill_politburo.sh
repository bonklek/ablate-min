#!/bin/bash
# politburo post-lane fill: fetch + run the five small native-frontier
# artifacts (rungs 13-17, <=1.1 GB each) serially, offline after fetch.
# Run AFTER the main lane reports (bandwidth + serial discipline).
log(){ echo "[$(date +%H:%M:%S)] $*"; }
export BENCH_PY=$HOME/bench/venv/bin/python
$BENCH_PY - <<'PY'
from huggingface_hub import snapshot_download as s
import os, shutil
RESERVE = int(os.environ.get("BENCH_DISK_RESERVE_GB", "8"))
# gate = reserve only (was a hard 25 GB head from the empty-disk days;
# on the shared 3.7 TB volume 25 GB never frees - whole PLAN SKIPped
# 2026-12-12 despite ample room for the 8 GB plan itself).
PLAN=[("AntonV/mamba2-130m-hf",0.6),("ai21labs/Jamba-tiny-dev",0.7),
      ("sentence-transformers/all-MiniLM-L6-v2",0.1),
      ("answerdotai/ModernBERT-base",0.7),("tiiuae/Falcon-H1-0.5B-Instruct",1.2),
      ("openai/whisper-tiny.en",0.2),("FreedomIntelligence/TinyDeepSeek-0.5B-base",1.1),
      ("openai-community/gpt2",0.2),
      ("facebook/opt-125m",0.3),("EleutherAI/pythia-160m",0.4),
      ("bigscience/bloom-560m",0.7),
      ("facebook/wav2vec2-base",0.4),
      ("Qwen/Qwen3-ASR-1.7B",4.7),
      ("facebook/opt-350m",1.3)]
for r,est in PLAN:
    free=shutil.disk_usage('/').free/1e9
    if free < est+RESERVE:
        print('FILL-SKIP',r,'free',round(free),flush=True); continue
    # '*.py' carries remote-code configs (configuration_nemotron_h.py):
    # an incomplete snapshot + local_files_only = IncompleteSnapshotError
    # killed HYB despite cached weights (box lane 2026-12-12).
    s(r, allow_patterns=['*.safetensors','*.json','*.model','*.py','tokenizer*','*.jinja','*.txt'])
    print('FILL-OK',r,'free_now',round(shutil.disk_usage('/').free/1e9),flush=True)
PY
for p in mamba2_probe jamba_probe bert_mlm_probe modernbert_probe falconh1_probe whisper_probe tinydeepseek_probe; do
  ( cd ~/bench/v6lab && HF_HOME=$HOME/.cache/huggingface HF_HUB_OFFLINE=1 \
      TRANSFORMERS_OFFLINE=1 $BENCH_PY $p.py >> ~/bench/boxlane.log 2>&1 )
  log "FILL-$p-EXIT $?"
done
echo "MXFILL-DONE"