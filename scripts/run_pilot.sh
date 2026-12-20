#!/usr/bin/env bash
# P6 pilot: 20 dev problems, one model per invocation (sft | base).
#
#   bash scripts/run_pilot.sh sft     # SFT adapter   -> runs/p6_pilot_sft.json
#   bash scripts/run_pilot.sh base    # base model    -> runs/p6_pilot_base.json
#
# Same split/seed for both, so the two runs are paired by problem id.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

WHICH="${1:-sft}"
SIZE="${2:-20}"
SEED="${3:-3}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if pgrep -f "eval/smoke_sft.py" >/dev/null 2>&1; then
  echo "already running: $(pgrep -f 'eval/smoke_sft.py' | head -1)"
  exit 0
fi

if [ "$WHICH" = "base" ]; then
  OUT="runs/p6_pilot_base.json"
  nohup "$HOME/venvs/cpagent/bin/python" eval/smoke_sft.py \
    --split dev --n "$SIZE" --seed "$SEED" --no-adapter --tag base --out "$OUT" \
    > /tmp/p6_pilot_base.log 2>&1 &
else
  OUT="runs/p6_pilot_sft.json"
  nohup "$HOME/venvs/cpagent/bin/python" eval/smoke_sft.py \
    --split dev --n "$SIZE" --seed "$SEED" --tag sft --out "$OUT" \
    > /tmp/p6_pilot_sft.log 2>&1 &
fi

echo "=== $(date '+%F %T') started $WHICH (n=$SIZE seed=$SEED) pid $! -> $OUT" | tee -a "/tmp/p6_pilot_$WHICH.log"
disown || true
sleep 3
echo "log: /tmp/p6_pilot_$WHICH.log"