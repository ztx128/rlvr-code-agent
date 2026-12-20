#!/usr/bin/env bash
# Full dev-20 evaluation for the two checkpoints that showed a sign of life.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
PY="$HOME/venvs/cpagent/bin/python"
RUN="outputs/sft_lora_r16_20261219-191020"

"$PY" eval/smoke_sft.py --n 20 --seed 3 --adapter "$RUN/ep6" --tag sft_ep6 \
  --out runs/p6_pilot_sft_ep6.json || exit 1
"$PY" eval/compare_pilots.py --sft runs/p6_pilot_sft_ep6.json \
  --base runs/p6_pilot_base.json --out runs/p6_pilot_compare_ep6.json || exit 1

"$PY" eval/smoke_sft.py --n 20 --seed 3 --adapter "$RUN/ep8" --tag sft_ep8 \
  --out runs/p6_pilot_sft_ep8.json || exit 1
"$PY" eval/compare_pilots.py --sft runs/p6_pilot_sft_ep8.json \
  --base runs/p6_pilot_base.json --out runs/p6_pilot_compare_ep8.json || exit 1

echo "=== $(date '+%F %T') done"