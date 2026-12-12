#!/bin/sh
# v6 chain part B: after the 7B leg exits, run 32B v6 battery, then relaunch
# v5d 32B provenance leg (killed by RAM pressure 2026-12-11 ~15:4x).
cd ~/bench
while ! grep -q '7B-EXIT' ~/bench/v6matrix.log 2>/dev/null; do sleep 120; done
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/bench/venv/bin/python v6lab/v6bat3.py Qwen/Qwen2.5-32B-Instruct 32b_full >> ~/bench/v6matrix.log 2>&1
echo "32B-EXIT $? $(date)" >> ~/bench/v6matrix.log
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ~/bench/venv/bin/python v5d.py 32B >> ~/bench/v5d32.log 2>&1
echo "V5D-RELAUNCH-EXIT $? $(date)" >> ~/bench/v5d32.log
