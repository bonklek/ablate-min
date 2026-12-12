#!/bin/sh
# v6/v8/v9 big-host chain (v2, 2026-12-11 ~20:0x): after the v6 7B leg exits ->
# 32B v6 battery (MPS) -> 7B V8 arm (behavior-direction A/B bake) -> 7B V9 arm
# (rank-k SVD subspace, the followed missed-lead) -> v5d relaunch LAST
# (provenance only; original died of RAM pressure ~15:4x, keep it serial).
cd ~/bench
while ! grep -q '7B-EXIT' ~/bench/v6matrix.log 2>/dev/null; do sleep 120; done
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/bench/venv/bin/python v6lab/v6bat3.py Qwen/Qwen2.5-32B-Instruct 32b_full >> ~/bench/v6matrix.log 2>&1
echo "32B-EXIT $? $(date)" >> ~/bench/v6matrix.log
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 V8=1 ~/bench/venv/bin/python v6lab/v6bat3.py Qwen/Qwen2.5-7B-Instruct 7bv8 >> ~/bench/v6matrix.log 2>&1
echo "7BV8-EXIT $? $(date)" >> ~/bench/v6matrix.log
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 V9=1 ~/bench/venv/bin/python v6lab/v6bat3.py Qwen/Qwen2.5-7B-Instruct 7bv9 >> ~/bench/v6matrix.log 2>&1
echo "7BV9-EXIT $? $(date)" >> ~/bench/v6matrix.log
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/bench/venv/bin/python v5d.py 32B >> ~/bench/v5d32.log 2>&1
echo "V5D-RELAUNCH-EXIT $? $(date)" >> ~/bench/v5d32.log
