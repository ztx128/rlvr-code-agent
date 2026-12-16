#!/usr/bin/env bash
# Probe 2: per-file sizes, dataset schema, and a couple of real rows.
set -uo pipefail
say() { printf '\n== %s ==\n' "$*"; }

say "tree sizes (data/)"
curl -s --max-time 30 "https://huggingface.co/api/datasets/deepmind/code_contests/tree/main/data" -o /tmp/cc_tree.json
python3 - <<'PY'
import json
d = json.load(open("/tmp/cc_tree.json"))
train = valid = test = 0
rows = []
for f in d:
    size = (f.get("lfs") or {}).get("size") or f.get("size") or 0
    name = f["path"].rsplit("/", 1)[-1]
    rows.append((name, size))
    if name.startswith("train"):
        train += size
    elif name.startswith("valid"):
        valid += size
    elif name.startswith("test"):
        test += size
gb = 1024 ** 3
print(f"  train shards: {sum(1 for n,_ in rows if n.startswith('train'))}, "
      f"total {train/gb:.2f} GiB")
print(f"  valid: {valid/gb:.3f} GiB, test: {test/gb:.3f} GiB")
for name, size in rows:
    if not name.startswith("train") or name.startswith("train-0000"):
        print(f"    {name:60s} {size/1024/1024:8.1f} MiB")
PY

say "dataset_infos.json (declared features/splits)"
curl -s --max-time 30 "https://huggingface.co/datasets/deepmind/code_contests/raw/main/dataset_infos.json" -o /tmp/cc_infos.json
python3 - <<'PY'
import json
try:
    d = json.load(open("/tmp/cc_infos.json"))
except Exception as e:
    print("  cannot parse:", e); raise SystemExit
for cfg, info in d.items():
    print("  config:", cfg)
    print("  splits:", {k: v.get("num_examples") for k, v in info.get("splits", {}).items()})
    for name, ft in info.get("features", {}).items():
        t = ft.get("type", {})
        print(f"    {name:34s} {json.dumps(t)[:150]}")
PY

say "server-side schema + first rows"
curl -s --max-time 60 "https://datasets-server.huggingface.co/first-rows?dataset=deepmind%2Fcode_contests&config=default&split=train" -o /tmp/cc_rows.json
python3 - <<'PY'
import json
try:
    d = json.load(open("/tmp/cc_rows.json"))
except Exception as e:
    print("  cannot parse:", e); raise SystemExit
if "error" in d:
    print("  error:", d["error"]); raise SystemExit
print("  features:")
for f in d.get("features", []):
    print("   ", f.get("name"), "->", str(f.get("type"))[:90])
rows = d.get("rows", [])
print(f"  rows returned: {len(rows)}")
if rows:
    r = rows[0]["row"]
    for k, v in r.items():
        s = json.dumps(v, ensure_ascii=False)
        print(f"    {k:24s} {s[:160]}")
PY