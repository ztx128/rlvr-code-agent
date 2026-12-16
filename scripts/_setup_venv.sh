#!/usr/bin/env bash
# Create the project venv and install the data-stage dependencies.
set -euo pipefail
VENV="$HOME/venvs/cpagent"

if [ ! -x "$VENV/bin/python" ]; then
  python3 -m venv "$VENV"
fi
"$VENV/bin/pip" -q install -U pip setuptools wheel
"$VENV/bin/pip" -q install pyarrow huggingface_hub tqdm

"$VENV/bin/python" - <<'PY'
import huggingface_hub
import pyarrow
import tqdm

print("pyarrow       ", pyarrow.__version__)
print("huggingface_hub", huggingface_hub.__version__)
print("tqdm          ", tqdm.__version__)
PY
"$VENV/bin/pip" show pyarrow huggingface_hub | grep -E '^(Name|Version|Location)'