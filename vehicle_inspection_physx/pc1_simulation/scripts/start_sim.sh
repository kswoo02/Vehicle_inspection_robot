#!/usr/bin/env bash
# Isaac Sim 켜고 맵·차·로봇까지 한 번에 올린다. 끝나면 mission.sh 로 시나리오 시작.
#   bash /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/scripts/start_sim.sh
# 이미 Isaac 이 켜져 있으면 장면만 새로 만든다.
set -euo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ISAAC_RUN="${ISAAC_RUN:-/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/tools/isaacsim-mcp-server/scripts/run_isaac_sim.sh}"
LOG_DIR="$S/../../output/logs"; mkdir -p "$LOG_DIR"
port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }

if port_open 8766; then
  echo "[1/2] Isaac Sim 이미 켜져 있음 (MCP :8766)"
else
  [ -x "$ISAAC_RUN" ] || { echo "Isaac 실행 스크립트 없음: $ISAAC_RUN"; exit 1; }
  (cd "$HOME" && setsid nohup "$ISAAC_RUN" > "$LOG_DIR/isaac.log" 2>&1 < /dev/null & echo $! > "$LOG_DIR/isaac.pid")   # 터미널과 분리 (닫아도 안 꺼짐)
  echo "[1/2] Isaac Sim 켜는 중 (로그 $LOG_DIR/isaac.log) ..."
fi

# --ui: UI 서버(:8000) 켜고 UI 브리지를 넣음 (브리지가 맵·차·로봇을 만들고 정차를 확인한 뒤 UI 의 [검사 시작]을 기다림)
if [ "${1:-}" = "--ui" ]; then
  UI_DIR="${UI_DIR:-$HOME/Vehicle_inspection_robot/inspection_ui}"
  if port_open 8000; then
    echo "[UI] 서버 이미 켜져 있음 (:8000)"
  else
    mkdir -p "$UI_DIR/data/logs"
    (cd "$UI_DIR" && setsid nohup env -u LD_LIBRARY_PATH .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 \
       > "$UI_DIR/data/logs/server.log" 2>&1 < /dev/null & echo $! > "$UI_DIR/data/logs/server.pid")
    for _ in $(seq 30); do port_open 8000 && break; sleep 0.5; done
    port_open 8000 && echo "[UI] 서버 켜짐 (:8000)" || { echo "[UI] 서버가 안 켜짐: $UI_DIR/data/logs/server.log"; exit 1; }
  fi
  echo "[2/2] UI 브리지 넣는 중 (맵 생성 + 정차 확인, Isaac 켜지는 것까지 최대 7분 기다림)"
  python3 -I "$S/kit_inject.py" "$S/../ros2_bridge/isaac_ui_bridge.py" --wait 420
  echo
  echo "브라우저: http://localhost:8000/  → 1~2분 뒤 '차량 정차' 가 뜨면 [검사 시작]"
  exit 0
fi

echo "[2/2] 맵·차·로봇 올리는 중 (Isaac 켜지는 것까지 최대 7분 기다림)"
python3 -I "$S/kit_inject.py" "$S/kit_setup_scene.py" --wait 420
echo
echo "(UI 로 쓰려면: bash $S/start_sim.sh --ui)"
echo "준비 끝. 시나리오 시작:  bash $S/mission.sh        (녹화까지:  bash $S/mission.sh --rec run25)"
echo "상태 보기:             python3 -I $S/mcp_status.py"
echo "멈추기:               bash $S/stop.sh"
