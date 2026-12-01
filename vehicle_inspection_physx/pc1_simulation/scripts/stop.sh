#!/usr/bin/env bash
# 시나리오 멈춤 + 녹화 토픽 끄기 + 일시정지 + (mission.sh --rec 로 켰으면) rosbag 정상 종료.
set -uo pipefail
S="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
python3 -I "$S/kit_inject.py" "$S/kit_stop.py"
for p in $(pgrep -f "ros2 bag record -s mcap"); do
  [ "$p" != "$$" ] && kill -INT "$p" 2>/dev/null && echo "rosbag 닫는 중 (PID $p)"
done
