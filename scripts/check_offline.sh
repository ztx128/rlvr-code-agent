#!/usr/bin/env bash
# Offline checks: everything here runs WITHOUT a GPU and WITHOUT any API key.
#
#   bash scripts/check_offline.sh
#
# Covers: sandbox judge, agent prompt/extraction, P4 statistics, P5 manifest
# contract, P6 single-turn loop (mocked client), serving layer imports.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
PY="${PY:-$HOME/venvs/cpagent/bin/python}"
if [ ! -x "$PY" ]; then PY=python3; fi

fail=0
step() { echo; echo "=== $* ==="; }

step "1/6 sandbox judge (no GPU)"
$PY -m unittest tests.test_sandbox -v 2>&1 | tail -5 || fail=1

step "2/6 agent prompt / code extraction"
$PY -m unittest tests.test_agent -v 2>&1 | tail -5 || fail=1

step "3/6 evaluation statistics (bootstrap CI / McNemar)"
$PY -m unittest tests.test_p4 -v 2>&1 | tail -5 || fail=1

step "4/6 dataset + manifest contract"
$PY -m unittest tests.test_p5 tests.test_sft -v 2>&1 | tail -6 || fail=1

step "5/6 single-turn pipeline (mocked model)"
$PY -m unittest tests.test_single_turn -v 2>&1 | tail -5 || fail=1

step "6/6 serving layer imports"
$PY -c "import serve.app, serve.sandbox_service, agent.vllm_client; print('serve imports OK')" || fail=1

echo
if [ "$fail" -eq 0 ]; then
  echo "ALL OFFLINE CHECKS PASSED"
else
  echo "SOME CHECKS FAILED"
fi
exit "$fail"