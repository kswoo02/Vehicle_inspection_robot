#!/usr/bin/env bash
# [수정 2026-12-02 사용자] Lynx 근접 추종·회수·함께 복귀 전체 시연을 한 번에 실행 (Isaac 켜기 -> 장면 -> 배치 -> Lynx 비전 -> 녹화 -> 미션).
#   bash pc1_simulation/scripts/lynx_demo/run_lynx_demo.sh [이름]          예) bash ... run_lynx_demo.sh demo1
#   GUI=0 bash ... run_lynx_demo.sh       화면 갱신 끄고 (빠름, 녹화는 그대로)
#   NO_BAG=1 bash ... run_lynx_demo.sh    rosbag 녹화 없이
#   (기본) 위치 추정 est: 엔코더+자이로로 제어, 바구니는 자홍색 마스킹      LOC_MODE=off: 정답 좌표 제어
#   UI=1 bash ...                         관제 UI(:8000) [검사 시작]으로 미션 시작 (이 PC 에 서버·중계 노드 자동 시작)
#   UI=remote bash ...                    관제 PC 가 따로 있음: 서버·중계 노드는 그 PC 에서 (ROS_DOMAIN_ID 같게), 여기선 [검사 시작]만 기다림
#   LOC_MODE=shadow bash ...              [sim2real] 위치 추정 기록만 (제어는 정답)   LYNX_OBS=gt: 바구니 위치 정답
# 멈추기: bash pc1_simulation/scripts/lynx_demo/stop_lynx_demo.sh
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S="$D/.."; ROOT="$(cd "$S/../.." && pwd)"
# 설치 패키지의 ROS/Isaac 환경 (install.sh 가 만듦, 원래 PC 의 ~/.bashrc 설정과 같음)
[ -f "$ROOT/../env_lynx.sh" ] && source "$ROOT/../env_lynx.sh"
NAME="${1:-lynx_demo}"
LOG="$ROOT/output/logs"; mkdir -p "$LOG" "$ROOT/output/bags"
ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-115}"
port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null; }
q() { python3 -I "$D/q.py" "$1"; }

# [2026-12-03 사용자] UI=1: 관제 서버(:8000) + ROS 2 중계 노드(서버 <-> Isaac 브리지)를 먼저 켬
#   중계 노드가 없으면 UI 의 [검사 시작]이 로봇에 전달되지 않음
if [ "${UI:-0}" = "1" ]; then
  UID_="$ROOT/external/Vehicle_inspection_robot/inspection_ui"; mkdir -p "$UID_/data/logs"
  [ -x "$UID_/.venv/bin/uvicorn" ] || { echo "UI venv 없음: cd $UID_ && python3 -m venv --system-site-packages .venv && .venv/bin/pip install -r requirements.txt"; exit 1; }
  if ! port_open 8000; then
    (cd "$UID_" && setsid nohup env -u LD_LIBRARY_PATH .venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000 > data/logs/server.log 2>&1 < /dev/null &)
    for _ in $(seq 30); do port_open 8000 && break; sleep 0.5; done
  fi
  port_open 8000 && echo "[0] 관제 서버 :8000" || { echo "  관제 서버 실패: $UID_/data/logs/server.log"; exit 1; }
  for p in $(pgrep -f "[r]os2/ros_bridge.py"); do kill "$p"; done; sleep 1
  (cd "$UID_" && setsid nohup env -u LD_LIBRARY_PATH bash -c "source /opt/ros/jazzy/setup.bash && source config/ros_env.sh >/dev/null && export ROS_DOMAIN_ID=$ROS_DOMAIN_ID && exec .venv/bin/python ros2/ros_bridge.py" > data/logs/ros_bridge.log 2>&1 < /dev/null &)
  for _ in $(seq 20); do grep -q "로봇 명령 채널 연결됨" "$UID_/data/logs/ros_bridge.log" && break; sleep 1; done
  grep -q "로봇 명령 채널 연결됨" "$UID_/data/logs/ros_bridge.log" && echo "[0] ROS 2 중계 노드 연결됨" || { echo "  중계 노드 실패: $UID_/data/logs/ros_bridge.log"; exit 1; }
fi
echo "[1/7] Isaac Sim 켜기"
bash "$S/start_sim.sh" > "$LOG/start_sim.log" 2>&1 || { echo "  실패: $LOG/start_sim.log"; exit 1; }
for _ in $(seq 200); do port_open 8766 && break; sleep 3; done
port_open 8766 || { echo "  Isaac MCP(:8766)가 안 열림: $LOG/isaac.log"; exit 1; }
sleep 10
echo "[2/7] 장면 + UI 브리지 (Lynx 시각 인계)"
timeout 500 python3 -I "$S/kit_inject.py" "$S/kit_ui_ros2_lynx.py" --wait 420 | tail -1
for _ in $(seq 80); do st=$(q 'import builtins,json;print(json.dumps(builtins.__dict__.get("UI_BRIDGE",{}).get("status"),ensure_ascii=False))'); echo "$st" | grep -q "대기" && break; sleep 3; done
echo "  $st"
echo "[3/7] 물품 배치"
python3 -I "$S/kit_inject.py" "$D/place_items.py" | tail -1
python3 -I "$S/kit_inject.py" "$D/basket_funnel.py" | tail -1
echo "[4/7] Lynx 비전 (YOLO, ROS 2)"
for p in $(pgrep -f "$S/lynx_vision.py"); do kill "$p"; done; sleep 1
(setsid nohup env -u LD_LIBRARY_PATH bash -c "source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=$ROS_DOMAIN_ID && export PYTHONPATH=$ROOT:\$PYTHONPATH:/usr/lib/python3/dist-packages && exec $ROOT/.venv_yolo/bin/python $S/lynx_vision.py" > "$LOG/lynx_vision.log" 2>&1 < /dev/null &)
for _ in $(seq 60); do grep -q "Stretch YOLO model" "$LOG/lynx_vision.log" && break; sleep 1; done
grep -q "Stretch YOLO model" "$LOG/lynx_vision.log" && echo "  켜짐" || { echo "  실패: $LOG/lynx_vision.log"; exit 1; }
sleep 5
# [sim2real 2026-12-03] LOC_MODE=shadow|est 면 Stretch 위치 추정을 붙임 (없으면 기존과 같음)
# [수정 2026-12-03 사용자] 기본값 = est (엔코더+자이로, 차 기준 보정 끔, 시작 때 브레이크+30초 자이로 보정).
#   LOC_MODE=off: 예전처럼 정답 좌표 제어.  Lynx 바구니는 기본 자홍색 마스킹 (LYNX_OBS=gt 면 정답)
LOC_MODE="${LOC_MODE:-est}"
if [ "$LOC_MODE" != "off" ]; then
  echo "[4.5] 위치 추정 ($LOC_MODE)"
  q "LOC_MODE_REQ='$LOC_MODE'; LOC_CORR_REQ='${LOC_CORR:-0}'
exec(open('$S/kit_loc_install.py').read())"
fi
# [원본] if [ -n "${LOC_MODE:-}" ]; then ... LOC_CORR_REQ='${LOC_CORR:-1}' ... fi
echo "[5/7] 녹화"
python3 -I "$S/kit_inject.py" "$S/kit_rec_start.py" | tail -1
if [ "${NO_BAG:-0}" != "1" ]; then
  OUT="$ROOT/output/bags/${NAME}_$(date +%m%d_%H%M%S)"; echo "$OUT" > "$LOG/last_bag.txt"
  (setsid nohup env -u LD_LIBRARY_PATH bash -c "source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=$ROS_DOMAIN_ID && exec ros2 bag record -s mcap -o '$OUT' /clock /joint_states /robot/pose /lynx/pose /mission/state /camera/head/image_raw /lidar/points /yolo/vehicle/image /yolo/items/image /minkowski/path /robot2/camera/rgb /robot2/vision/stretch /robot2/handover/command /robot2/handover/status" > "$LOG/bag_$NAME.log" 2>&1 < /dev/null &)
  sleep 6; pgrep -f "ros2 bag record -s mcap" > /dev/null && echo "  bag: $OUT" || echo "  bag 실패: $LOG/bag_$NAME.log"
fi
echo "[6/7] 화면"
if [ "${GUI:-1}" = "0" ]; then q 'from omni.kit.viewport.utility import get_active_viewport;get_active_viewport().updates_enabled=False;print("  화면 갱신 끔")'; fi
# [수정 2026-12-03 사용자] UI=1: 미션을 여기서 시작하지 않고 관제 UI(http://localhost:8000)의 [검사 시작]을 기다림
#   (여기서 바로 시작하면 브리지에 검사 번호가 없어 UI 로 이벤트가 하나도 안 감)
if [ "${UI:-0}" = "1" ] || [ "${UI:-0}" = "remote" ]; then
  echo "[7/7] 관제 UI 에서 [검사 시작]을 누르세요 (UI=$UI)"
else
  echo "[7/7] 미션 시작"
  python3 -I "$S/kit_inject.py" "$S/kit_start_mission.py" | tail -1
fi
echo
echo "진행 보기:  python3 -I $D/stage_watch.py $D"
echo "멈추기:    bash $D/stop_lynx_demo.sh       (bag 닫고 영상: bash $D/stop_lynx_demo.sh --video)"
