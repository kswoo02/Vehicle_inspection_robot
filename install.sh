#!/usr/bin/env bash
# 차량 검문 로봇 - Lynx 근접 추종·회수·함께 복귀 버전 (2026-12-02) 설치 스크립트.
# 압축 푼 폴더에서 한 번만 실행:
#   bash install.sh                 경로 바꾸기 + YOLO venv(원래 PC 와 같은 버전) 만들기 + 환경 점검
#   bash install.sh --no-venv       경로 바꾸기 + 환경 점검만
#   ISAACSIM_ROOT=/opt/isaacsim bash install.sh     Isaac Sim 이 ~/isaacsim 이 아닐 때
# 필요(따로 설치): Ubuntu 24.04, NVIDIA 드라이버(CUDA 12.8 이상, 원래 PC 580), Isaac Sim 5.1.0 standalone, ROS 2 Jazzy
# 이 스크립트는 sudo 를 쓰지 않고 ~/.bashrc 도 바꾸지 않는다. ROS 환경은 env_lynx.sh 를 시연 스크립트가 알아서 읽는다.
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$PKG/vehicle_inspection_physx"
EXT="$ROOT/external"; DL="$EXT/Downloads"
ISAACSIM_ROOT="${ISAACSIM_ROOT:-$HOME/isaacsim}"
cd "$PKG"

echo "[1/4] 경로 바꾸기 -> $PKG"
mapfile -t FILES < <(grep -rlI -e "/home/rokey" -e "~/Downloads" -e "~/door_opening" -e "~/tools/isaacsim-mcp-server" \
    -e "\$HOME/tools/isaacsim-mcp-server" -e "~/Vehicle_inspection_robot" -e "~/vehicle_inspection_physx" \
    --exclude=install.sh --exclude-dir=env_snapshot --exclude-dir=.git --exclude-dir=.venv --exclude-dir=.venv_yolo --exclude-dir=output --exclude-dir=.pytest_cache . || true)
for f in "${FILES[@]}"; do
  sed -i \
    -e "s#/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx_grip#$ROOT#g" \
    -e "s#/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx#$ROOT#g" \
    -e "s#/home/rokey/vehicle_inspection_sim2real#$PKG/vehicle_inspection_sim2real#g" \
    -e "s#/home/rokey/Downloads/chan_isolated/merged#$PKG#g" \
    -e "s#/home/rokey/Downloads/Vehicle_inspection_robot-main/vehicle_inspection_physx_grip#$ROOT#g" \
    -e "s#/home/rokey/vehicle_inspection_physx#$ROOT#g"   -e "s#~/vehicle_inspection_physx#$ROOT#g" \
    -e "s#/home/rokey/Downloads#$DL#g"                    -e "s#~/Downloads#$DL#g" \
    -e "s#/home/rokey/door_opening/.venv_yolo#$ROOT/.venv_yolo#g" -e "s#~/door_opening/.venv_yolo#$ROOT/.venv_yolo#g" \
    -e "s#/home/rokey/door_opening/assets/stretch4_urdf_v6#$DL/stretch4_urdf_v6#g" \
    -e "s#/home/rokey/tools/isaacsim-mcp-server#$EXT/tools/isaacsim-mcp-server#g" \
    -e "s#~/tools/isaacsim-mcp-server#$EXT/tools/isaacsim-mcp-server#g" \
    -e "s#\$HOME/tools/isaacsim-mcp-server#$EXT/tools/isaacsim-mcp-server#g" \
    -e "s#/home/rokey/Vehicle_inspection_robot#$EXT/Vehicle_inspection_robot#g" -e "s#~/Vehicle_inspection_robot#$EXT/Vehicle_inspection_robot#g" \
    -e "s#/home/rokey/isaacsim#$ISAACSIM_ROOT#g" \
    -e "s#/home/rokey#$HOME#g" \
    "$f"
done
echo "    ${#FILES[@]} 개 파일 수정"
left=$(grep -rlI "/home/rokey" --exclude=install.sh --exclude-dir=env_snapshot --exclude-dir=.git --exclude-dir=.venv --exclude-dir=.venv_yolo --exclude-dir=output --exclude-dir=.pytest_cache . | wc -l || true)
echo "    남은 원래 PC 경로가 든 파일: $left 개 (0 이어야 정상)"

echo "[2/4] ROS / Isaac 환경 파일 (env_lynx.sh)"
cat > "$PKG/env_lynx.sh" <<ENV
# 원래 PC 의 ~/.bashrc ROS 설정과 같음. 시연 스크립트가 자동으로 source 함.
export ISAACSIM_ROOT="\${ISAACSIM_ROOT:-$ISAACSIM_ROOT}"
export ROS_DOMAIN_ID="\${ROS_DOMAIN_ID:-115}"
export ROS_DISTRO=jazzy
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
case ":\${LD_LIBRARY_PATH:-}:" in *":\$ISAACSIM_ROOT/exts/isaacsim.ros2.bridge/jazzy/lib:"*) ;; *)
  export LD_LIBRARY_PATH="\${LD_LIBRARY_PATH:-}:\$ISAACSIM_ROOT/exts/isaacsim.ros2.bridge/jazzy/lib";; esac
ENV
echo "    $PKG/env_lynx.sh"

if [[ "${1:-}" != "--no-venv" ]]; then
  echo "[3/4] YOLO venv (.venv_yolo, 원래 PC 와 같은 패키지 버전, 수 GB 내려받음)"
  env -u LD_LIBRARY_PATH -u PYTHONPATH python3 -m venv "$ROOT/.venv_yolo"
  env -u LD_LIBRARY_PATH -u PYTHONPATH "$ROOT/.venv_yolo/bin/pip" install --upgrade pip
  env -u LD_LIBRARY_PATH -u PYTHONPATH "$ROOT/.venv_yolo/bin/pip" install -r "$PKG/env_snapshot/venv_yolo_freeze.txt" \
      --extra-index-url https://download.pytorch.org/whl/cu128
  env -u LD_LIBRARY_PATH -u PYTHONPATH "$ROOT/.venv_yolo/bin/python" -c "import torch, ultralytics; print('    torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'ultralytics', ultralytics.__version__)"
else
  echo "[3/4] YOLO venv 건너뜀 (--no-venv)"
fi

echo "[4/4] 환경 점검"
ok() { echo "    [OK] $*"; }; bad() { echo "    [없음] $*"; MISSING=1; }; MISSING=0
[ -x "$ISAACSIM_ROOT/isaac-sim.sh" ] && ok "Isaac Sim: $ISAACSIM_ROOT ($(cat "$ISAACSIM_ROOT/VERSION" 2>/dev/null | cut -c1-20))" \
  || bad "Isaac Sim 5.1.0 이 $ISAACSIM_ROOT 에 없음 -> 설치 후 ISAACSIM_ROOT=<위치> bash install.sh --no-venv"
grep -q "^5\.1\." "$ISAACSIM_ROOT/VERSION" 2>/dev/null || echo "    [주의] Isaac Sim 버전이 5.1 이 아님 (원래 PC: $(head -1 env_snapshot/versions.txt >/dev/null; grep 'Isaac Sim' env_snapshot/versions.txt))"
[ -f /opt/ros/jazzy/setup.bash ] && ok "ROS 2 Jazzy" || bad "ROS 2 Jazzy -> https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html (ros-jazzy-desktop)"
dpkg -s ros-jazzy-rosbag2-storage-mcap >/dev/null 2>&1 && ok "rosbag2 mcap" || bad "sudo apt install ros-jazzy-rosbag2-storage-mcap"
dpkg -s ros-jazzy-cv-bridge >/dev/null 2>&1 && ok "cv_bridge" || bad "sudo apt install ros-jazzy-cv-bridge"
python3 -c "import cv2, PIL, numpy" 2>/dev/null && ok "시스템 python3: cv2, PIL, numpy (영상 변환)" || bad "sudo apt install python3-opencv python3-pil python3-numpy"
command -v nvidia-smi >/dev/null && ok "GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)" || bad "NVIDIA 드라이버"
[ -x "$ROOT/.venv_yolo/bin/python" ] && ok "YOLO venv" || bad "YOLO venv -> bash install.sh"
echo
[ "$MISSING" = 0 ] && echo "설치 완료. 실행: bash vehicle_inspection_physx/pc1_simulation/scripts/lynx_demo/run_lynx_demo.sh" \
                   || echo "위 [없음] 항목을 설치한 뒤 다시: bash install.sh --no-venv   (경로는 이미 바뀌어 있어 다시 해도 안전)"
echo "자세한 안내: README_설치_실행.md"
