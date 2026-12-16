#!/usr/bin/env bash
# Probe HF reachability and the CodeContests dataset metadata.
# Read-only: no downloads, no writes.
set -uo pipefail

say() { printf '\n== %s ==\n' "$*"; }

say "network"
for url in https://huggingface.co https://hf-mirror.com https://cdn-lfs.huggingface.co; do
  code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 12 "$url" 2>/dev/null || echo "ERR")
  printf '  %-40s %s\n' "$url" "$code"
done

say "HF_ENDPOINT in environment"
if [ -n "${HF_ENDPOINT:-}" ]; then
  printf '  set: %s\n' "${HF_ENDPOINT}"
else
  printf '  unset in this shell (scripts will read it from .env at runtime)\n'
fi

say "dataset api: deepmind/code_contests"
curl -s --max-time 30 https://huggingface.co/api/datasets/deepmind/code_contests -o /tmp/cc_api.json
printf '  bytes: %s\n' "$(stat -c %s /tmp/cc_api.json 2>/dev/null || echo 0)"
python3 - <<'PY'
import json
try:
    d = json.load(open("/tmp/cc_api.json"))
except Exception as e:
    print("  parse failed:", e)
    raise SystemExit
print("  id:", d.get("id"))
print("  license:", d.get("cardData", {}).get("license"))
print("  downloads:", d.get("downloads"), "likes:", d.get("likes"))
print("  lastModified:", d.get("lastModified"))
print("  gated:", d.get("gated"), "private:", d.get("private"))
print("  tags:", d.get("tags"))
print("  files:")
for s in d.get("siblings", []):
    print("    ", s.get("rfilename"))
PY

say "dataset card head (license section)"
curl -s --max-time 30 https://huggingface.co/datasets/deepmind/code_contests/raw/main/README.md -o /tmp/cc_card.md
printf '  card bytes: %s\n' "$(stat -c %s /tmp/cc_card.md 2>/dev/null || echo 0)"
grep -in -m 20 -E 'licen|cc-by|apache|usage|restrict' /tmp/cc_card.md || echo "  (no license lines matched)"