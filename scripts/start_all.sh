#!/usr/bin/env bash
# One-command start for the P7 demo: vLLM (OpenAI API) + FastAPI (single-turn solve) + UI.
#
#   bash scripts/start_all.sh             # start both, wait for health, print URLs
#   bash scripts/start_all.sh --stop      # stop both
#
# No Docker: vLLM runs in its own venv, the API runs in the project venv, and the
# sandbox is an in-process bounded thread pool (serve/sandbox_service.py).
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

APP_PORT="${APP_PORT:-8000}"
VLLM_PORT="${VLLM_PORT:-8001}"
MODEL="${MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
APP_PY="${APP_PY:-$HOME/venvs/cpagent/bin/python}"
mkdir -p runs

stop_all() {
  for pat in "serve.app:app" "vllm.entrypoints.openai.api_server"; do
    pids=$(pgrep -f "$pat" || true)
    if [ -n "$pids" ]; then
      echo "stopping $pat ($pids)"
      kill $pids 2>/dev/null || true
    fi
  done
  sleep 2
  echo "stopped"
}

if [ "${1:-}" = "--stop" ]; then
  stop_all
  exit 0
fi

echo "=== [1/2] vLLM on :$VLLM_PORT ==="
if curl -sf "http://127.0.0.1:$VLLM_PORT/v1/models" >/dev/null 2>&1; then
  echo "vLLM already running"
else
  bash scripts/start_vllm.sh --daemon || { echo "vLLM failed to start" >&2; exit 1; }
fi

echo "=== [2/2] FastAPI on :$APP_PORT ==="
if curl -sf "http://127.0.0.1:$APP_PORT/health" >/dev/null 2>&1; then
  echo "API already running"
else
  VLLM_URL="http://127.0.0.1:$VLLM_PORT/v1" MODEL_NAME="$MODEL" \
    setsid nohup "$APP_PY" -m uvicorn serve.app:app --host 127.0.0.1 --port "$APP_PORT" \
    > runs/api.log 2>&1 < /dev/null &
  echo "API starting (pid $!) -> runs/api.log"
  for i in $(seq 1 60); do
    if curl -sf "http://127.0.0.1:$APP_PORT/health" >/dev/null 2>&1; then
      echo "API ready after ${i}s"
      break
    fi
    sleep 1
  done
fi

echo
echo "UI      : http://127.0.0.1:$APP_PORT/"
echo "health  : http://127.0.0.1:$APP_PORT/health"
echo "vLLM API: http://127.0.0.1:$VLLM_PORT/v1/models"
echo "logs    : runs/vllm.log, runs/api.log"
echo "stop    : bash scripts/start_all.sh --stop"
curl -s "http://127.0.0.1:$APP_PORT/health" || echo "(health check failed — see runs/api.log)"