#!/usr/bin/env bash
# 차량 검문 로봇 (vehicle_inspection_physx_grip, 팀원 install.sh 기반 + 이 복사본 경로 규칙 1줄 추가 2026-12-01) - 다른 PC 설치 스크립트. 압축 푼 폴더에서 한 번 실행:
#   bash install.sh                 (YOLO venv 까지 만듦)
#   bash install.sh --no-venv       (경로만 바꿈)
# 하는 일
#  1) 코드·설정 안의 원래 PC 절대경로(/home/rokey/..., ~/Downloads 등)를 이 폴더 기준으로 바꾼다
#  2) YOLO 추론용 venv (.venv_yolo, ultralytics 8.4.220 + torch 2.11 cu128) 를 만든다
# 필요: Ubuntu 24.04, NVIDIA 드라이버 (CUDA 12.8 지원), Isaac Sim 5.1.0 standalone (기본 ~/isaacsim), ROS 2 Jazzy (녹화·UI 용)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXT="$ROOT/external"
DL="$EXT/Downloads"
cd "$ROOT"

echo "[1/2] 경로 바꾸기 -> $ROOT"
# 바꿀 텍스트 파일 (바이너리 USD/모델은 건드리지 않음)
mapfile -t FILES < <(grep -rlI -e "/home/rokey" -e "~/Downloads" -e "~/door_opening" -e "~/tools/isaacsim-mcp-server" \
    -e "~/Vehicle_inspection_robot" -e "~/vehicle_inspection_physx" --exclude=install.sh . || true)
for f in "${FILES[@]}"; do
  sed -i \
    -e "s#/home/rokey/Downloads/Vehicle_inspection_robot-main/vehicle_inspection_physx_grip#$ROOT#g" \
    -e "s#/home/rokey/vehicle_inspection_physx#$ROOT#g"   -e "s#~/vehicle_inspection_physx#$ROOT#g" \
    -e "s#/home/rokey/Downloads#$DL#g"                    -e "s#~/Downloads#$DL#g" \
    -e "s#/home/rokey/door_opening/.venv_yolo#$ROOT/.venv_yolo#g" -e "s#~/door_opening/.venv_yolo#$ROOT/.venv_yolo#g" \
    -e "s#/home/rokey/door_opening/assets/stretch4_urdf_v6#$DL/stretch4_urdf_v6#g" \
    -e "s#/home/rokey/tools/isaacsim-mcp-server#$EXT/tools/isaacsim-mcp-server#g" -e "s#~/tools/isaacsim-mcp-server#$EXT/tools/isaacsim-mcp-server#g" \
    -e "s#/home/rokey/Vehicle_inspection_robot#$EXT/Vehicle_inspection_robot#g" -e "s#~/Vehicle_inspection_robot#$EXT/Vehicle_inspection_robot#g" \
    -e "s#/home/rokey#$HOME#g" \
    "$f"
done
echo "    ${#FILES[@]} 개 파일 수정"

if [[ "${1:-}" != "--no-venv" ]]; then
  echo "[2/2] YOLO venv 만들기 (.venv_yolo, 수 GB 내려받음)"
  env -u LD_LIBRARY_PATH -u PYTHONPATH python3 -m venv "$ROOT/.venv_yolo"
  env -u LD_LIBRARY_PATH -u PYTHONPATH "$ROOT/.venv_yolo/bin/pip" install --upgrade pip
  env -u LD_LIBRARY_PATH -u PYTHONPATH "$ROOT/.venv_yolo/bin/pip" install \
      torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
  env -u LD_LIBRARY_PATH -u PYTHONPATH "$ROOT/.venv_yolo/bin/pip" install -r "$ROOT/requirements_yolo.txt"
  "$ROOT/.venv_yolo/bin/python" -c "import torch, ultralytics; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'ultralytics', ultralytics.__version__)"
fi
echo "완료. 실행 방법은 설치_및_실행.md"
