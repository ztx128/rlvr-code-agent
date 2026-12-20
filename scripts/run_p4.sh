#!/usr/bin/env bash
# P4 runner (concurrency benchmark, scale-up, ablation).
#
#   bash scripts/run_p4.sh jobs
#   bash scripts/run_p4.sh run --job t1_serial --concurrency 1
#   bash scripts/run_p4.sh run --job scale --concurrency 4
#   bash scripts/run_p4.sh report
#
# eval/p4.py loads .env itself (same rule as run_agent_val.sh: read only, never
# printed, an exported variable always wins).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

V="${CPAGENT_PYTHON:-$HOME/venvs/cpagent/bin/python}"
exec "$V" eval/p4.py "$@"