#!/usr/bin/env bash
# Full P5 rejection sampling, detached from the calling shell.
#
#   bash scripts/run_p5_full.sh            # 37 CNY more, hard stop at 49.7 CNY total
#   bash scripts/run_p5_full.sh 20         # custom remaining budget (CNY)
#
# Two guards, both on the confirmed price (2 CNY/M in, 8 CNY/M out):
#   --max-cost-cny     this process only  (default 37)
#   --budget-total-cny this + spend already on disk (default 49.7)
# so a crash/restart cannot reset the budget.
#
# Resumable: rerun after any interruption and it skips finished problems.
# Progress: tail -f runs/p5/full.log
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

BUDGET="${1:-37}"
TOTAL="${2:-49.7}"
mkdir -p runs/p5

if pgrep -f "eval/p5_sft.py" >/dev/null 2>&1; then
  echo "already running (pid $(pgrep -f 'eval/p5_sft.py' | head -1)); tail -f runs/p5/full.log"
  exit 0
fi

nohup env LLM_CONCURRENCY=6 "$HOME/venvs/cpagent/bin/python" eval/p5_sft.py \
  --concurrency 6 --max-cost-cny "$BUDGET" --budget-total-cny "$TOTAL" \
  >> runs/p5/full.log 2>&1 &
echo "=== $(date '+%F %T') started, remaining=${BUDGET} CNY, total=${TOTAL} CNY, pid $!" >> runs/p5/full.log
disown || true
sleep 2
echo "started; tail -f runs/p5/full.log"