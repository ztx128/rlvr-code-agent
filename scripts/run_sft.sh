#!/usr/bin/env bash
# Full LoRA SFT run, detached from the calling shell.
#   bash scripts/run_sft.sh          # 689 rows x 3 epochs (~30 min)
#   bash scripts/run_sft.sh --smoke 32 --steps 20
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
mkdir -p outputs

if pgrep -f "train/sft.py" >/dev/null 2>&1; then
  echo "already running (pid $(pgrep -f 'train/sft.py' | head -1)); tail -f /tmp/sft-full.log"
  exit 0
fi

export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
nohup "$HOME/venvs/cpagent/bin/python" train/sft.py "$@" > /tmp/sft-full.log 2>&1 &
echo "=== $(date '+%F %T') started pid $! -> /tmp/sft-full.log" | tee -a /tmp/sft-full.log
disown || true
sleep 3
tail -n 3 /tmp/sft-full.log