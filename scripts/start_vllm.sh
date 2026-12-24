#!/usr/bin/env bash
# Start the vLLM OpenAI-compatible server for Qwen2.5-Coder-1.5B-Instruct on an 8 GiB GPU.
#
# Tuning notes (measurements come from docs/p7-report.md):
#   * weights: 1.5B in fp16 = 3.1 GiB, so gpu_memory_utilization must leave room for
#     the KV cache *and* the driver/CUDA context on an 8 GiB laptop card -> 0.62.
#   * max_model_len 4096: the single-turn prompt is ~1.4k tokens at p90 (statement +
#     samples), the model answers ~0.5k, and a retry appends feedback (~+0.2k). 4096
#     gives head-room without wasting KV cache.
#   * --max-num-seqs 8 keeps batching small enough that the FastAPI layer stays
#     responsive on this GPU.
#
#   bash scripts/start_vllm.sh            # foreground
#   bash scripts/start_vllm.sh --daemon   # background, logs to runs/vllm.log
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

MODEL="${MODEL:-Qwen/Qwen2.5-Coder-1.5B-Instruct}"
PORT="${VLLM_PORT:-8001}"
GPU_UTIL="${GPU_UTIL:-0.62}"
MAX_LEN="${MAX_MODEL_LEN:-4096}"
MAX_SEQS="${MAX_NUM_SEQS:-8}"
VLLM_PY="${VLLM_PY:-$HOME/venvs/vllm/bin/python}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export VLLM_USE_V1="${VLLM_USE_V1:-0}"
# The model weights are cached locally; without this, vLLM calls the Hub for
# metadata at startup and fails whenever the network/proxy is unavailable.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

if [ ! -x "$VLLM_PY" ]; then
  echo "vLLM venv missing: $VLLM_PY (run bash scripts/install_vllm.sh)" >&2
  exit 1
fi

CMD=("$VLLM_PY" -m vllm.entrypoints.openai.api_server
     --model "$MODEL" --served-model-name "$MODEL"
     --host 127.0.0.1 --port "$PORT"
     --gpu-memory-utilization "$GPU_UTIL"
     --max-model-len "$MAX_LEN"
     --max-num-seqs "$MAX_SEQS"
     --dtype float16
     --disable-log-requests)

if [ "${1:-}" = "--daemon" ]; then
  mkdir -p runs
  # setsid: detach from the calling shell's process group, otherwise a killed
  # terminal/job takes the server down with it.
  setsid nohup "${CMD[@]}" > runs/vllm.log 2>&1 < /dev/null &
  echo "vLLM starting (pid $!) -> runs/vllm.log"
  echo "waiting for http://127.0.0.1:$PORT/v1/models ..."
  for i in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; then
      echo "vLLM ready after ${i}s"
      exit 0
    fi
    sleep 1
  done
  echo "vLLM did not become ready in 180s; see runs/vllm.log" >&2
  exit 1
fi

exec "${CMD[@]}"