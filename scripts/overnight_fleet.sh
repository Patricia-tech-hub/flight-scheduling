#!/bin/bash
# Overnight fleet runs: full day with at most 14, 13, 12 aircraft, 3 hours each.
# Each run starts from the previous run's best schedule (or the 15-aircraft result).
# Results: results/fleet14, fleet13, fleet12 (schedule.csv, kpis.json, progress.csv, run.log)
cd "$(dirname "$0")/.."
HOURS=${HOURS:-3}
prev=results/all/schedule.csv
for n in 14 13 12; do
  out=results/fleet$n
  mkdir -p $out
  hint=""
  [ -f "$prev" ] && hint="--hint $prev"
  echo "$(date '+%F %T') start fleet <= $n ($HOURS h) $hint"
  python3 -m scheduler.run --max-aircraft $n --time-limit $((HOURS * 3600)) --workers 12 \
      --out $out $hint > $out/run.log 2>&1
  echo "$(date '+%F %T') done fleet <= $n: $(grep -E '^solver:|^no schedule' $out/run.log | tr '\n' ' ')"
  [ -f "$out/schedule.csv" ] && prev=$out/schedule.csv
done
echo "$(date '+%F %T') all done"
