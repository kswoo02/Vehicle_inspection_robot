#!/usr/bin/env bash
# [수정 2026-12-02 사용자] 시연 멈춤 + rosbag 정상 종료 + Lynx 비전 끄기. --video 면 마지막 bag 을 mp4 로.
set -uo pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; S="$D/.."; ROOT="$(cd "$S/../.." && pwd)"; LOG="$ROOT/output/logs"
python3 -I "$S/kit_inject.py" "$S/kit_stop.py" | tail -1
# [수정 2026-12-03] 녹화 프로세스가 12개 남아 디스크를 채움 -> 이름이 "ros2 bag record" 인 것 전부 닫고, 10초 뒤 남은 것은 강제 종료
for p in $(pgrep -f "[r]os2 bag record"); do kill -INT "$p" 2>/dev/null && echo "rosbag 닫는 중 ($p)"; done
for _ in $(seq 10); do pgrep -f "[r]os2 bag record" >/dev/null || break; sleep 1; done
pgrep -f "[r]os2 bag record" >/dev/null && { pkill -9 -f "[r]os2 bag record"; echo "rosbag 강제 종료"; }
# [원본] for p in $(pgrep -f "^/usr/bin/python3 /opt/ros/jazzy/bin/ros2 bag record -s mcap"); do kill -INT "$p" && echo "rosbag 닫는 중 ($p)"; done
for p in $(pgrep -f "$S/lynx_vision.py"); do kill "$p"; done
if [ "${1:-}" = "--video" ] && [ -f "$LOG/last_bag.txt" ]; then
  sleep 3; B="$(cat "$LOG/last_bag.txt")"; O="$ROOT/output/videos/$(basename "$B")"; mkdir -p "$O"
  env -u LD_LIBRARY_PATH bash -c "source /opt/ros/jazzy/setup.bash && python3 '$S/bag_to_video.py' '$B' '$O' full" && echo "영상: $O"
fi
# [2026-12-03] UI=1 로 켠 ROS 2 중계 노드도 끔 (관제 서버는 그대로 둠: 기록 유지)
for p in $(pgrep -f "[r]os2/ros_bridge.py"); do kill "$p" 2>/dev/null; done
