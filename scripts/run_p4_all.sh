#!/usr/bin/env bash
# One-shot P4 pipeline. Resumable: every job skips problems that already have a
# result, so re-running this after an interruption continues where it stopped.
#
#   bash scripts/run_p4_all.sh            # concurrency 4 everywhere
#   bash scripts/run_p4_all.sh 6          # concurrency 6 (also bumps LLM_CONCURRENCY)
#
# Logs to runs/p4/p4-run.log as well as the terminal.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

CONC="${1:-4}"
export LLM_CONCURRENCY="${LLM_CONCURRENCY:-$CONC}"
V="${CPAGENT_PYTHON:-$HOME/venvs/cpagent/bin/python}"
mkdir -p runs/p4
LOG=runs/p4/p4-run.log

run() {
  echo "=== $(date '+%F %T') :: $*" | tee -a "$LOG"
  "$V" eval/p4.py "$@" 2>&1 | tee -a "$LOG"
}

echo "concurrency=$CONC LLM_CONCURRENCY=$LLM_CONCURRENCY" | tee -a "$LOG"

# task 1: identical 20 problems, serial vs concurrent, then replay both ways
run run --job t1_serial --concurrency 1
run run --job t1_concurrent --concurrency "$CONC"
run run --job t1_replay_serial
run run --job t1_replay_concurrent

# task 2: dev 200 + test 800-1600 (50) + valid 20
run run --job scale --concurrency "$CONC"

# task 3: 5 configs on the same 40 dev problems
for job in abl_base abl_thinking_on abl_tokens_8192 abl_reflect_off abl_stress_on; do
  run run --job "$job" --concurrency "$CONC"
done

# aggregate
run report
echo "=== $(date '+%F %T') :: done" | tee -a "$LOG"