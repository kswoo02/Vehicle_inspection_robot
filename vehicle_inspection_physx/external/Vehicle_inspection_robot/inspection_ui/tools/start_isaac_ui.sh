#!/usr/bin/env bash
# 차량 검문 UI + Isaac Sim 한 번에 켜기.
#   1) UI 서버 (uvicorn, :8000)     2) Isaac Sim 5.1 + MCP 확장 (:8766, 화면 있음)
#   3) Isaac 안에 브리지 넣기 (장면 생성 → 라이다 정차 확인 → UI 의 [검사 시작] 대기)
# 사용: bash tools/start_isaac_ui.sh        (inspection_ui/ 어디서 실행해도 됨)
# 끄기: Isaac 창 닫기 + 서버는 이 스크립트가 출력한 PID kill
set -euo pipefail
UI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PACKAGE_BRIDGE="$UI_DIR/../../../pc1_simulation/ros2_bridge/isaac_ui_bridge.py"
DEFAULT_BRIDGE="$HOME/door_opening/ui/isaac_ui_bridge.py"
if [ -f "$PACKAGE_BRIDGE" ]; then
  DEFAULT_BRIDGE="$PACKAGE_BRIDGE"
fi
BRIDGE="${BRIDGE:-$DEFAULT_BRIDGE}"
ISAAC_RUN="${ISAAC_RUN:-/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/tools/isaacsim-mcp-server/scripts/run_isaac_sim.sh}"
PORT="${PORT:-8000}"
LOG_DIR="$UI_DIR/data/logs"; mkdir -p "$LOG_DIR"

port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

[ -f "$BRIDGE" ] || { echo "브리지 없음: $BRIDGE"; exit 1; }
[ -x "$UI_DIR/.venv/bin/uvicorn" ] || { echo "UI venv 없음: cd $UI_DIR && python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt"; exit 1; }

# 1) 서버
if port_open "$PORT"; then
  echo "[1/3] UI 서버 이미 켜져 있음 (:$PORT)"
else
  (cd "$UI_DIR" && nohup env -u LD_LIBRARY_PATH .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port "$PORT" > "$LOG_DIR/server.log" 2>&1 &
   echo $! > "$LOG_DIR/server.pid")
  for _ in $(seq 30); do port_open "$PORT" && break; sleep 0.5; done
  port_open "$PORT" || { echo "서버가 켜지지 않음: $LOG_DIR/server.log"; exit 1; }
  echo "[1/3] UI 서버 켜짐 (:$PORT, PID $(cat "$LOG_DIR/server.pid"), 로그 $LOG_DIR/server.log)"
fi

# 1-2) Roboflow 검사 서비스 (위험/안전 판정, :8767). 키는 환경변수 또는 키 파일에서 읽고 화면에 찍지 않는다.
RF_DIR="$HOME/door_opening/inspection_rf"; RF_ENV="$RF_DIR/roboflow.env"; RF_PY="$HOME/door_opening/.venv_inspection/bin/python"
if port_open 8767; then
  echo "[1/3] Roboflow 검사 서비스 이미 켜져 있음 (:8767)"
elif [ -n "${ROBOFLOW_API_KEY:-}" ] || [ -f "$RF_ENV" ]; then
  [ -x "$RF_PY" ] || { echo "검사 서비스 venv 없음: cd ~/door_opening && python3 -m venv .venv_inspection && .venv_inspection/bin/pip install -r inspection_rf/requirements.txt"; exit 1; }
  ( set -a; [ -f "$RF_ENV" ] && . "$RF_ENV"; set +a
    cd "$RF_DIR" && nohup "$RF_PY" server.py > "$LOG_DIR/inspection_rf.log" 2>&1 & echo $! > "$LOG_DIR/inspection_rf.pid" )
  for _ in $(seq 20); do port_open 8767 && break; sleep 0.5; done
  port_open 8767 && echo "[1/3] Roboflow 검사 서비스 켜짐 (:8767, 로그 $LOG_DIR/inspection_rf.log)" \
                 || echo "[1/3] Roboflow 검사 서비스가 켜지지 않음 → 로컬 YOLO(생수만)로 진행. 로그: $LOG_DIR/inspection_rf.log"
else
  echo "[1/3] Roboflow 키 없음 ($RF_ENV) → 로컬 YOLO(생수만)로 판정"
fi

# 2) Isaac Sim
if port_open 8766; then
  echo "[2/3] Isaac Sim (MCP :8766) 이미 켜져 있음"
else
  [ -x "$ISAAC_RUN" ] || { echo "Isaac 실행 스크립트 없음: $ISAAC_RUN"; exit 1; }
  (cd "$HOME" && nohup "$ISAAC_RUN" > "$LOG_DIR/isaac.log" 2>&1 &)
  echo "[2/3] Isaac Sim 켜는 중 (로그 $LOG_DIR/isaac.log) ..."
fi

# 3) 브리지
echo "[3/3] Isaac 에 브리지 넣는 중 (장면 생성까지 30~60 s)"
python3 "$UI_DIR/tools/isaac_inject.py" "$BRIDGE" --wait 400
echo
echo "브라우저: http://localhost:$PORT/   (오른쪽 위 '서버 연결됨', 왼쪽 '차량 정차: 정차 확인' 이 뜨면 검사 시작 가능)"
echo "Isaac 상태: Script Editor 에서 print(UI_BRIDGE['status'])"
