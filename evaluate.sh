#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
MODE=${1:-final}
N=${2:-20}
[[ "$MODE" == final || "$MODE" == direct ]] || exit 2
[[ "$N" =~ ^[1-9][0-9]*$ ]] || exit 2
OUT="$HOME/kw_rl_termprj_2026/mission/logs/submission_eval_${MODE}_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT"
for i in $(seq -w 1 "$N"); do
  echo "========== $MODE RUN $i / $N =========="
  RL_MODE="$MODE" bash "$HERE/run_final.sh" --no-viewer --runs 1 --fall dnf --csv "$OUT/run_${i}.csv" > "$OUT/run_${i}.log" 2>&1 || { tail -n 40 "$OUT/run_${i}.log"; exit 1; }
  cat "$OUT/run_${i}.csv"
done
python3 "$HERE/summarize.py" "$OUT"
echo "RESULT DIRECTORY: $OUT"
