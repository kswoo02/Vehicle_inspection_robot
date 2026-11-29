#!/usr/bin/env bash
# 실행: ./run.sh <단계 1~4> [--window]   (기본 헤드리스, 로그는 output/stepN.log)
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STEP="${1:-4}"; shift || true
HEAD="--headless"; [ "${1:-}" = "--window" ] && HEAD=""
ISAAC=$(python3 -c "import re,sys;print(next(m.group(1) for l in open(sys.argv[1]) for m in [re.match(r'\s*isaac_sim:\s*(\S+)',l)] if m))" "$ROOT/config/paths.yaml")
mkdir -p "$ROOT/output"
cd "$ROOT"
echo "Isaac Sim: $ISAAC  /  단계 $STEP  /  로그 output/step$STEP.log"
PYTHONUNBUFFERED=1 "$ISAAC/python.sh" scripts/main.py --step "$STEP" $HEAD 2>&1 | tee "output/step$STEP.log" | grep -E --line-buffered "^\[FAIL\]|^\[RESULT\]|^\[main\] \[(임무|위험 물품 처리 완료|놓기 확인|집기 보류)"
