#!/usr/bin/env bash
# Reinstall vLLM from a domestic mirror (PyPI direct was too slow here).
set -uo pipefail
VENV="$HOME/venvs/vllm"
MIRROR="${MIRROR:-https://pypi.tuna.tsinghua.edu.cn/simple}"
pkill -f "venvs/vllm/bin/pip install" 2>/dev/null
sleep 2
rm -rf "$VENV"
python3 -m venv "$VENV" || exit 1
"$VENV/bin/pip" install -q -U pip wheel -i "$MIRROR" 2>&1 | tail -2
echo "venv ready, installing vllm 0.8.5 from $MIRROR"
"$VENV/bin/pip" install --no-cache-dir vllm==0.8.5 -i "$MIRROR" 2>&1 | tail -30
echo "=== versions ==="
"$VENV/bin/python" -c 'import torch, vllm; print("torch", torch.__version__, "vllm", vllm.__version__)' 2>&1 | tail -2