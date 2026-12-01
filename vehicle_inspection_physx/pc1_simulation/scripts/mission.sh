#!/usr/bin/env bash
# 시나리오 1 시작 (start_sim.sh 로 장면을 올린 뒤).
#   bash mission.sh              시나리오만
#   bash mission.sh --rec run25  녹화 토픽 + rosbag 녹화(백그라운드) 같이 시작, stop.sh 가 bag 도 닫음
set -euo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="$S/../../output/logs"; mkdir -p "$LOG_DIR"

if [ "${1:-}" = "--rec" ]; then
  NAME="${2:-run}"
  python3 -I "$S/kit_inject.py" "$S/kit_rec_start.py"
  nohup "$S/record_bag.sh" "$NAME" > "$LOG_DIR/bag_$NAME.log" 2>&1 &
  echo $! > "$LOG_DIR/bag.pid"
  echo "rosbag 녹화 시작 ($NAME, 로그 $LOG_DIR/bag_$NAME.log)"
  sleep 3
fi
python3 -I "$S/kit_inject.py" "$S/kit_start_mission.py"
echo "상태 보기: python3 -I $S/mcp_status.py"
