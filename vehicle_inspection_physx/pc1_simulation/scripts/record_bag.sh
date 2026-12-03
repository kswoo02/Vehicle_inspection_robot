#!/usr/bin/env bash
# 메인 미션 녹화 (호스트 ROS 2 Jazzy). Isaac 쪽에서 rec_start() 를 먼저 실행할 것.
#   pc1_simulation/scripts/record_bag.sh run22      -> output/bags/run22_<시각>/
set -e
NAME="${1:-run}"
# [수정] 격리 테스트(chan_isolated) 경로로 변경 2026-12-02
OUT="/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/output/bags/${NAME}_$(date +%m%d_%H%M%S)"
# [원본] OUT="$HOME/vehicle_inspection_physx/output/bags/${NAME}_$(date +%m%d_%H%M%S)"
mkdir -p "$(dirname "$OUT")"
exec env -u LD_LIBRARY_PATH bash -c "source /opt/ros/jazzy/setup.bash && exec ros2 bag record -s mcap -o '$OUT' \
  /clock /joint_states /robot/pose /lynx/pose /mission/state /camera/head/image_raw /lidar/points \
  /yolo/vehicle/image /yolo/items/image /minkowski/path"
