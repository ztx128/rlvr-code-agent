#!/usr/bin/env bash
# Environment probe for the cp-agent project.
# Read-only: touches nothing except a temp dir it removes itself.
# Usage: bash scripts/check_env.sh
set -uo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${CPAGENT_VENV:-$HOME/venvs/cpagent}"
PASS=0
FAIL=0
WARN=0

ok()   { printf '  [ OK ]   %s\n' "$*"; PASS=$((PASS+1)); }
bad()  { printf '  [FAIL]   %s\n' "$*"; FAIL=$((FAIL+1)); }
warn() { printf '  [WARN]   %s\n' "$*"; WARN=$((WARN+1)); }
sec()  { printf '\n== %s ==\n' "$*"; }

sec "platform"
printf '  %s\n' "$(uname -srm)"
if grep -qi microsoft /proc/version 2>/dev/null; then ok "running inside WSL"; else warn "not WSL (expected WSL2 Ubuntu)"; fi
printf '  project: %s\n' "$PROJECT_DIR"

sec "python"
if command -v python3 >/dev/null 2>&1; then
  ok "python3: $(python3 -V 2>&1)"
else
  bad "python3 not found"
fi
if [ -x "$VENV/bin/python" ]; then
  ok "venv exists: $VENV ($("$VENV/bin/python" -V 2>&1))"
else
  warn "venv missing: $VENV  -> python3 -m venv \"$VENV\""
fi

sec "toolchain"
for c in g++ make git; do
  if command -v "$c" >/dev/null 2>&1; then
    ok "$c: $(command -v "$c")"
  else
    bad "$c not found"
  fi
done
if command -v g++ >/dev/null 2>&1; then
  printf '  %s\n' "$(g++ --version | head -1)"
fi

sec "gpu"
if command -v nvidia-smi >/dev/null 2>&1; then
  INFO="$(nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader 2>&1)"
  if [ -n "$INFO" ]; then ok "nvidia-smi: $INFO"; else bad "nvidia-smi produced no output"; fi
  printf '  %s\n' "$(nvidia-smi | grep -oE 'CUDA (UMD )?Version: [0-9.]+' || echo 'CUDA version not reported')"
else
  bad "nvidia-smi not found (WSL CUDA passthrough broken?)"
fi

sec "isolation (sandbox prerequisites)"
if command -v bwrap >/dev/null 2>&1; then
  if bwrap --ro-bind / / --dev /dev --proc /proc --unshare-all --die-with-parent true 2>/dev/null; then
    ok "bwrap smoke test passed ($(command -v bwrap))"
    if bwrap --ro-bind / / --unshare-net --dev /dev --proc /proc --die-with-parent sh -c 'true' 2>/dev/null; then
      ok "bwrap --unshare-net works (network isolation available)"
    else
      warn "bwrap --unshare-net failed -> no network isolation"
    fi
  else
    bad "bwrap present but smoke test failed"
  fi
else
  bad "bwrap not installed -> apt-get install -y bubblewrap"
fi
for c in nsjail firejail cmake; do
  command -v "$c" >/dev/null 2>&1 && printf '  [info]   %s: %s\n' "$c" "$(command -v "$c")"
done

sec "cgroup (memory limiting)"
if [ -f /sys/fs/cgroup/cgroup.controllers ]; then
  CTL="$(cat /sys/fs/cgroup/cgroup.controllers)"
  printf '  cgroup v2 controllers: %s\n' "$CTL"
  case "$CTL" in
    *memory*) ok "cgroup v2 memory controller advertised" ;;
    *) warn "cgroup v2 memory controller NOT advertised" ;;
  esac
else
  warn "no /sys/fs/cgroup/cgroup.controllers (unified hierarchy not in use)"
fi
if [ -f /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
  ok "cgroup v1 memory controller available (hybrid); limit_in_bytes=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes)"
  if [ -w /sys/fs/cgroup/memory ]; then
    ok "cgroup v1 memory root writable by $(id -un) -> limits without sudo"
  else
    warn "cgroup v1 memory root NOT writable by $(id -un) -> needs sudo or systemd-run --user"
  fi
fi
if [ ! -f /sys/fs/cgroup/cgroup.controllers ] && [ ! -f /sys/fs/cgroup/memory/memory.limit_in_bytes ]; then
  warn "no memory cgroup at all -> rely on rlimit AS only (imprecise for C++)"
fi

sec "resources"
printf '  mem:  %s\n' "$(free -h | awk '/^Mem:/{print $2" total, "$7" available"}')"
printf '  disk: %s available on %s\n' "$(df -h "$PROJECT_DIR" | awk 'NR==2{print $4}')" "$PROJECT_DIR"

sec "config (values masked)"
if [ -f "$PROJECT_DIR/.env" ]; then
  set -a; . "$PROJECT_DIR/.env"; set +a
  ok ".env found"
else
  warn ".env not found -> cp .env.example .env"
fi
# Never print values: .env holds credentials. Length only.
for v in LLM_BASE_URL LLM_MODEL LLM_API_KEY; do
  val="${!v:-}"
  if [ -z "$val" ]; then
    bad "$v is empty"
  else
    ok "$v is set (len=${#val})"
  fi
done
printf '  HF_ENDPOINT=%s\n' "${HF_ENDPOINT:-<unset>}"

sec "torch (only if venv exists)"
if [ -x "$VENV/bin/python" ]; then
  "$VENV/bin/python" - <<'PY'
try:
    import torch
except Exception as e:
    print(f"  [WARN]   torch not importable: {e}")
else:
    print(f"  [ OK ]   torch {torch.__version__} (built for CUDA {torch.version.cuda})")
    print(f"  [ OK ]   cuda available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"  [ OK ]   device: {p.name}, {p.total_memory/1024**3:.2f} GiB")
        print(f"  [ OK ]   capability sm_{p.major}{p.minor}, bf16 supported: {torch.cuda.is_bf16_supported()}")
PY
else
  warn "skip torch probe (no venv)"
fi

printf '\n== summary ==\n  pass=%d  warn=%d  fail=%d\n' "$PASS" "$WARN" "$FAIL"
[ "$FAIL" -eq 0 ] || exit 1