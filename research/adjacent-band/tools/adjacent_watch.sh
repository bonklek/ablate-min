#!/bin/bash
# Watch for all 12 NAMED adjacent legs, not raw counts.
D=~/bench/adjacent
M="v024_qwen_p v024_qwen_fetch v024_smollm2_p v024_smollm2_fetch v024_phi3_p v024_phi3_fetch pr107_qwen_p pr107_qwen_fetch pr107_smollm2_p pr107_smollm2_fetch pr107_phi3_p pr107_phi3_fetch"
while true; do
  n=0; miss=""
  for k in $M; do grep -aq "ADJ LEG-OK ${k/_/ }" $D/collect.log 2>/dev/null || true
    arm=$(echo $k | cut -d_ -f1); rest=${k#*_}; arch=$(echo $rest | cut -d_ -f1); path=$(echo $rest | cut -d_ -f2-)
    grep -aq "ADJ LEG-OK $arm $arch $path" $D/collect.log && n=$((n+1)) || miss="$miss $k"
  done
  [ $n -eq 12 ] && { echo "ADJ-WATCH $(date -u +%FT%TZ) COMPLETE 12/12" >> $D/watch.log; exit 0; }
  grep -aq "COLLECT-DONE" $D/collect.log && [ $n -lt 12 ] && { echo "ADJ-WATCH $(date -u +%FT%TZ) EARLY-DONE $n/12 missing:$miss" >> $D/watch.log; exit 1; }
  sleep 120
done
