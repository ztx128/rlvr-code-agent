#!/usr/bin/env bash
# Run the agent on N problems with the strong backend.
#
#   bash scripts/run_agent_val.sh 5 valid          # smoke run
#   bash scripts/run_agent_val.sh 20 valid --stress
#
# Credentials come from .env, which this script sources into the environment and
# never prints. Nothing here writes the key to a log or a trace file.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

if [ -f .env ]; then
  set -a
  # shellcheck disable=SC1091
  . ./.env
  set +a
fi

if [ -z "${LLM_BASE_URL:-}" ] || [ -z "${LLM_MODEL:-}" ] || [ -z "${LLM_API_KEY:-}" ]; then
  echo "LLM_BASE_URL / LLM_MODEL / LLM_API_KEY are not set (checked .env and the environment)" >&2
  exit 2
fi

N="${1:-5}"
SPLIT="${2:-valid}"
shift 2 2>/dev/null || true

V="$HOME/venvs/cpagent/bin/python"
exec "$V" agent/run_one.py --split "$SPLIT" --n "$N" --seed 3 --backend strong "$@"