"""`.env` loader shared by the CLI tools and the serving layer.

Values are read into `os.environ` (never printed, never logged). Existing
environment variables win, so `FOO=1 python ...` still overrides the file.
"""
from __future__ import annotations

import os
from typing import Dict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(ROOT, ".env")


def load_dotenv(path: str = DEFAULT_PATH) -> Dict[str, str]:
    """Parse KEY=VALUE lines into os.environ; returns the keys that were set."""
    loaded: Dict[str, str] = {}
    if not os.path.exists(path):
        return loaded
    with open(path, encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value
                loaded[key] = value
    return loaded


def price_pair() -> tuple:
    """(input_price, output_price) in ¥ per 1M tokens, 0 when unset."""
    return (float(os.environ.get("LLM_PRICE_IN_PER_M", 0) or 0),
            float(os.environ.get("LLM_PRICE_OUT_PER_M", 0) or 0))


def estimate_cost(prompt_tokens: int, completion_tokens: int) -> float | None:
    price_in, price_out = price_pair()
    if not price_in and not price_out:
        return None
    return prompt_tokens / 1e6 * price_in + completion_tokens / 1e6 * price_out