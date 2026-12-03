#!/usr/bin/env bash
# [수정 2026-12-02 사용자] 시연 멈춤 + rosbag 정상 종료 + Lynx 비전 끄기. --video 면 마지막 bag 을 mp4 로.
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; S="$D/.."; ROOT="$(cd "$S/../.." && pwd)"; LOG="$ROOT/output/logs"
python3 -I "$S/kit_inject.py" "$S/kit_stop.py" | tail -1
for p in $(pgrep -f "^/usr/bin/python3 /opt/ros/jazzy/bin/ros2 bag record -s mcap"); do kill -INT "$p" && echo "rosbag 닫는 중 ($p)"; done
for p in $(pgrep -f "$S/lynx_vision.py"); do kill "$p"; done
if [ "${1:-}" = "--video" ] && [ -f "$LOG/last_bag.txt" ]; then
  sleep 3; B="$(cat "$LOG/last_bag.txt")"; O="$ROOT/output/videos/$(basename "$B")"; mkdir -p "$O"
  env -u LD_LIBRARY_PATH bash -c "source /opt/ros/jazzy/setup.bash && python3 '$S/bag_to_video.py' '$B' '$O' full" && echo "영상: $O"
fi
