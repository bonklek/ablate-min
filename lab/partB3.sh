#!/bin/bash
# post-wake queue, reordered: fastest discriminating rows first (7BV8/7BV9
# on FIXED kit), 32B last, then v5d relaunch (provenance). Offline env forced.
cd ~/bench || exit 9
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
if [ -e /tmp/partb3.lock ] && kill -0 "$(cat /tmp/partb3.lock)" 2>/dev/null; then
  echo "PARTB3-ALREADY pid $(cat /tmp/partb3.lock)"; exit 0; fi
echo $$ > /tmp/partb3.lock
run(){ V6LAB=$HOME/bench/v6lab "$HOME/bench/venv/bin/python" "v6lab/$1" "$2" "$3" >> ~/bench/v6matrix.log 2>&1; echo "$4 $?" >> ~/bench/v6matrix.log; }
V8=1 run v6bat3.py Qwen/Qwen2.5-7B-Instruct 7bv8 7BV8-EXIT
V9=1 run v6bat3.py Qwen/Qwen2.5-7B-Instruct 7bv9 7BV9-EXIT
V7=1 run v6bat3.py Qwen/Qwen2.5-32B-Instruct 32b_full 32B-EXIT
bash ~/bench/relaunch_v5d.sh >> ~/bench/v6matrix.log 2>&1; echo "V5D-RELAUNCH-EXIT $?" >> ~/bench/v6matrix.log
echo "V6-MATRIX-DONE" >> ~/bench/v6matrix.log
