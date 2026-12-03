#!/usr/bin/env bash
# [수정 2026-12-02 사용자] Lynx 근접 추종·회수·함께 복귀 전체 시연을 한 번에 실행 (Isaac 켜기 -> 장면 -> 배치 -> Lynx 비전 -> 녹화 -> 미션).
#   bash pc1_simulation/scripts/lynx_demo/run_lynx_demo.sh [이름]          예) bash ... run_lynx_demo.sh demo1
#   GUI=0 bash ... run_lynx_demo.sh       화면 갱신 끄고 (빠름, 녹화는 그대로)
#   NO_BAG=1 bash ... run_lynx_demo.sh    rosbag 녹화 없이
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
echo "[4/7] Lynx 비전 (YOLO, ROS 2)"
for p in $(pgrep -f "$S/lynx_vision.py"); do kill "$p"; done; sleep 1
(setsid nohup env -u LD_LIBRARY_PATH bash -c "source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=$ROS_DOMAIN_ID && export PYTHONPATH=$ROOT:\$PYTHONPATH:/usr/lib/python3/dist-packages && exec $ROOT/.venv_yolo/bin/python $S/lynx_vision.py" > "$LOG/lynx_vision.log" 2>&1 < /dev/null &)
for _ in $(seq 60); do grep -q "Stretch YOLO model" "$LOG/lynx_vision.log" && break; sleep 1; done
grep -q "Stretch YOLO model" "$LOG/lynx_vision.log" && echo "  켜짐" || { echo "  실패: $LOG/lynx_vision.log"; exit 1; }
sleep 5
echo "[5/7] 녹화"
python3 -I "$S/kit_inject.py" "$S/kit_rec_start.py" | tail -1
if [ "${NO_BAG:-0}" != "1" ]; then
  OUT="$ROOT/output/bags/${NAME}_$(date +%m%d_%H%M%S)"; echo "$OUT" > "$LOG/last_bag.txt"
  (setsid nohup env -u LD_LIBRARY_PATH bash -c "source /opt/ros/jazzy/setup.bash && export ROS_DOMAIN_ID=$ROS_DOMAIN_ID && exec ros2 bag record -s mcap -o '$OUT' /clock /joint_states /robot/pose /lynx/pose /mission/state /camera/head/image_raw /lidar/points /yolo/vehicle/image /yolo/items/image /minkowski/path /robot2/camera/rgb /robot2/vision/stretch /robot2/handover/command /robot2/handover/status" > "$LOG/bag_$NAME.log" 2>&1 < /dev/null &)
  sleep 6; pgrep -f "ros2 bag record -s mcap" > /dev/null && echo "  bag: $OUT" || echo "  bag 실패: $LOG/bag_$NAME.log"
fi
echo "[6/7] 화면"
if [ "${GUI:-1}" = "0" ]; then q 'from omni.kit.viewport.utility import get_active_viewport;get_active_viewport().updates_enabled=False;print("  화면 갱신 끔")'; fi
echo "[7/7] 미션 시작"
python3 -I "$S/kit_inject.py" "$S/kit_start_mission.py" | tail -1
echo
echo "진행 보기:  python3 -I $D/stage_watch.py $D"
echo "멈추기:    bash $D/stop_lynx_demo.sh       (bag 닫고 영상: bash $D/stop_lynx_demo.sh --video)"
