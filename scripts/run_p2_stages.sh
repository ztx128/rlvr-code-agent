#!/usr/bin/env bash
# P2 staged build driver. Run inside tmux:
#
#   tmux new -s p2 'bash scripts/run_p2_stages.sh 2>&1 | tee -a data/processed/stages.log'
#
# Stages: 200 -> 1000 -> 3000. Each stage writes its own output directory and
# prints elapsed time plus the drop statistics before the next stage starts.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

V="$HOME/venvs/cpagent/bin/python"
WORKERS="${WORKERS:-4}"
TARGET="${TARGET:-3000}"
STAMP="$(date +%H:%M:%S)"

run_stage() {
  local label="$1" target="$2" outdir="$3"
  echo
  echo "############################################################"
  echo "# stage ${label}: target=${target} -> ${outdir}  (start $(date +%H:%M:%S))"
  echo "############################################################"
  local t0
  t0=$(date +%s)
  "$V" data/build.py --split train --target "$target" --workers "$WORKERS" --out-dir "$outdir"
  local rc=$?
  local dt=$(( $(date +%s) - t0 ))
  echo "--- stage ${label} finished: ${dt}s (rc=${rc}) ---"
  if [ -f "${outdir}/build_report_train.json" ]; then
    "$V" - "$outdir" <<'PY'
import json, sys
out = sys.argv[1]
d = json.load(open(f"{out}/build_report_train.json"))
print(f"  scanned={d['scanned']} kept={d['kept']} skipped={d['skipped']} "
      f"wall={d['wall_seconds']}s rate={d['rows_per_second']}/s")
print(f"  buckets: {json.dumps(d['rating_buckets'], ensure_ascii=False)}")
print(f"  drops  : {json.dumps(d['drop_reasons'], ensure_ascii=False)}")
PY
  fi
  return $rc
}

echo "P2 staged build starting at ${STAMP} (workers=${WORKERS}, final target=${TARGET})"

# valid / test are small; always rebuild so their caps match the train split
echo "== building valid split =="
"$V" data/build.py --split valid --target 1000 --workers "$WORKERS" --out-dir data/processed
echo "== building test split =="
"$V" data/build.py --split test --target 1000 --workers "$WORKERS" --out-dir data/processed

run_stage "200"   200                data/processed/stage200
run_stage "1000"  1000               data/processed/stage1000
run_stage "final" "$TARGET"          data/processed

echo
echo "== validation =="
"$V" data/validate.py --splits train || true
echo
echo "== sample re-verification (20 problems, independent per-test path) =="
"$V" data/verify_sample.py --n 20 --seed 7 || true
echo
echo "== statistics =="
"$V" data/stats.py
echo
echo "all stages done at $(date +%H:%M:%S)"