#!/usr/bin/env bash
# P6 post-training evaluation: train-set recall + dev pilot + paired comparison.
#
#   bash scripts/run_p6_eval.sh [adapter]
#
# Writes runs/p6_pilot_train_recall_ep10.json, runs/p6_pilot_sft_ep10.json and
# runs/p6_pilot_compare_ep10.json. Local GPU only, no API cost.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
PY="$HOME/venvs/cpagent/bin/python"
ADAPTER="${1:-}"

if [ -n "$ADAPTER" ]; then
  A1=(--adapter "$ADAPTER")
else
  A1=()
fi

echo "=== $(date '+%F %T') train-set recall (20, seed 7)"
"$PY" eval/p6_train_recall.py --n 20 --seed 7 "${A1[@]}" \
  --out runs/p6_pilot_train_recall_ep10.json || exit 1

echo "=== $(date '+%F %T') dev pilot (20, seed 3)"
"$PY" eval/smoke_sft.py --n 20 --seed 3 "${A1[@]}" --tag sft_ep10 \
  --out runs/p6_pilot_sft_ep10.json || exit 1

echo "=== $(date '+%F %T') comparison"
"$PY" eval/compare_pilots.py --sft runs/p6_pilot_sft_ep10.json \
  --base runs/p6_pilot_base.json --out runs/p6_pilot_compare_ep10.json || exit 1

echo "=== $(date '+%F %T') done"