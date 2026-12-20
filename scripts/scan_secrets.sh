#!/usr/bin/env bash
# Scan the working tree AND the full git history for secrets / private data.
#
#   bash scripts/scan_secrets.sh            # scan everything
#   bash scripts/scan_secrets.sh --tree     # skip history (fast)
#
# Exit code 1 means something matched; review the hits manually.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

PATTERNS=(
  'sk-[A-Za-z0-9_-]{16,}'                       # OpenAI-style keys
  '(?i)(api[_-]?key|secret[_-]?key|access[_-]?token|password|passwd|bearer)[[:space:]]*[:=][[:space:]]*["'"'"'][^"'"'"']{8,}'
  'eyJ[A-Za-z0-9_-]{20,}\.[A-Za-z0-9_-]{20,}'   # JWT
  '(^|[^0-9])(10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|192\.168\.[0-9]{1,3}\.[0-9]{1,3}|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3})'
  '/home/[a-z_][a-z0-9_-]*/'                    # absolute user paths
  'C:\\\\Users\\\\[A-Za-z0-9._-]+'
  '[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}'   # emails (review allow-list)
)

ALLOW_EMAILS='noreply@anthropic\.com|noreply@github\.com|you@example\.com|example\.com|@qq\.com'
EXCLUDE='\.(safetensors|bin|pt|pth|db|sqlite|png|jpg|jpeg|gif|ico|lock)$'

status=0
echo "=== 1. working tree ==="
for pat in "${PATTERNS[@]}"; do
  hits=$(grep -rInE --exclude-dir=.git --exclude-dir=__pycache__ \
          --exclude-dir=runs --exclude-dir=outputs --exclude-dir=data \
          --include='*' -e "$pat" . 2>/dev/null \
         | grep -vE "$ALLOW_EMAILS" \
         | grep -vE 'scan_secrets\.sh|p6-full-report\.md|LICENSE' || true)
  if [ -n "$hits" ]; then
    echo "--- pattern: $pat"
    echo "$hits" | head -20
    status=1
  fi
done

if [ "${1:-}" != "--tree" ]; then
  echo
  echo "=== 2. git history (all commits, all paths) ==="
  for pat in "${PATTERNS[@]}"; do
    hits=$(git log -p --all --pretty=format: 2>/dev/null \
           | grep -nE -e "$pat" \
           | grep -vE "$ALLOW_EMAILS" || true)
    if [ -n "$hits" ]; then
      echo "--- pattern: $pat (${#hits} bytes of hits)"
      echo "$hits" | head -15
      status=1
    fi
  done
fi

echo
echo "=== 3. repository size ==="
git count-objects -vH | grep -E 'size-pack|size:'
echo "largest tracked files:"
git ls-files -z | xargs -0 -r du -h 2>/dev/null | sort -rh | head -8

echo
if [ "$status" -eq 0 ]; then
  echo "RESULT: clean (no matches above the allow-list)"
else
  echo "RESULT: review the hits above"
fi
exit "$status"