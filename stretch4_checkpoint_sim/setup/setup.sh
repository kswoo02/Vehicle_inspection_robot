#!/usr/bin/env bash
# 설치: config/paths.yaml 에 Isaac Sim 경로를 적음. (선택) --yolo / --video 가상환경 만들기.
# Isaac Sim 파이썬에는 아무것도 설치하지 않습니다.
# 사용: setup/setup.sh [Isaac Sim 폴더] [--yolo] [--video]
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ISAAC=""; YOLO=0; VIDEO=0
for a in "$@"; do case "$a" in --yolo) YOLO=1;; --video) VIDEO=1;; *) ISAAC="$a";; esac; done
if [ -z "$ISAAC" ]; then
  for c in "$HOME/isaacsim" "$HOME/isaac-sim" "/opt/isaacsim" "$HOME/.local/share/ov/pkg/isaac-sim-5.1.0"; do [ -x "$c/python.sh" ] && { ISAAC="$c"; break; }; done
fi
[ -x "$ISAAC/python.sh" ] || { echo "Isaac Sim 폴더를 찾지 못했습니다. 예) setup/setup.sh /home/<사용자>/isaacsim"; exit 1; }
python3 - "$ROOT/config/paths.yaml" "$ISAAC" <<'PY'
import sys, re
p, isaac = sys.argv[1], sys.argv[2]
s = open(p, encoding="utf-8").read()
s = re.sub(r"(?m)^isaac_sim:.*$", "isaac_sim: " + isaac, s)
open(p, "w", encoding="utf-8").write(s)
print("config/paths.yaml: isaac_sim =", isaac)
PY
chmod +x "$ROOT/run.sh" "$ROOT/setup/"*.sh "$ROOT/tools/"*.sh 2>/dev/null || true
if [ $YOLO -eq 1 ]; then python3 -m venv "$ROOT/.venv_yolo" && "$ROOT/.venv_yolo/bin/pip" install -r "$ROOT/setup/requirements_yolo.txt"; fi
if [ $VIDEO -eq 1 ]; then python3 -m venv "$ROOT/.venv_video" && "$ROOT/.venv_video/bin/pip" install -r "$ROOT/setup/requirements_video.txt"; fi
echo "설치 끝. 다음: setup/check_env.sh  ->  ./run.sh 4"
