#!/usr/bin/env bash
# 환경 점검: OS, GPU·드라이버, Isaac Sim 경로·버전, 디스크. 아무것도 설치하거나 바꾸지 않습니다.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ok(){ echo "  [OK]   $*"; }; warn(){ echo "  [주의] $*"; }; bad(){ echo "  [없음] $*"; FAIL=1; }
FAIL=0
echo "== OS"
if [ -f /etc/os-release ]; then . /etc/os-release; echo "  $PRETTY_NAME"; case "$VERSION_ID" in 22.04|24.04) ok "Ubuntu $VERSION_ID";; *) warn "확인한 버전은 Ubuntu 22.04 / 24.04";; esac; fi
echo "== GPU / 드라이버"
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | sed 's/^/  /'
  MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  [ "${MEM:-0}" -ge 8000 ] && ok "VRAM ${MEM} MiB" || warn "VRAM ${MEM} MiB (8 GB 이상 권장, 16 GB 에서 확인)"
  DRV=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)
  [ "${DRV:-0}" -ge 570 ] && ok "드라이버 $DRV" || warn "드라이버 $DRV (Isaac Sim 5.1 은 570 이상 권장, 이 패키지는 580.178 에서 확인)"
  nvidia-smi --query-gpu=name --format=csv,noheader | grep -qiE "RTX" && ok "RTX GPU (RT 코어)" || warn "RTX(RT 코어) GPU 가 아니면 렌더링(카메라)이 안 됩니다"
  RUN=$(nvidia-smi --query-compute-apps=process_name --format=csv,noheader 2>/dev/null | grep -ci "kit\|isaac" || true)
  [ "${RUN:-0}" -gt 0 ] && warn "다른 Isaac Sim 이 GPU 를 쓰고 있습니다 (느려지거나 메모리 부족)"
else bad "nvidia-smi 없음 (NVIDIA 드라이버 설치 필요)"; fi
echo "== Isaac Sim"
ISAAC=$(python3 - "$ROOT/config/paths.yaml" <<'PY' 2>/dev/null
import sys,re
for l in open(sys.argv[1]):
    m=re.match(r"\s*isaac_sim:\s*(\S+)", l)
    if m: print(m.group(1))
PY
)
if [ -x "$ISAAC/python.sh" ]; then ok "python.sh: $ISAAC/python.sh"; [ -f "$ISAAC/VERSION" ] && { V=$(cat "$ISAAC/VERSION"); echo "  버전 $V"; case "$V" in 5.1.0*) ok "Isaac Sim 5.1.0";; *) warn "확인한 버전은 5.1.0";; esac; }
else bad "config/paths.yaml 의 isaac_sim 경로에 python.sh 가 없음 ($ISAAC) -> setup/setup.sh 를 먼저 실행"; fi
echo "== 디스크"
df -h "$ROOT" | tail -1 | awk '{print "  남은 공간 "$4" ("$6")"}'
echo "== 패키지 파일"
for f in assets/scene/"korean_checkpoint(1).usda" assets/scene/sonata_isaac_clean.usd assets/scene/items/water_bottle.usda \
         assets/robot/stretch4/usd/stretch4_sg4_omni.usd assets/robot/lynx_basket/basket_robot_scene.usd scripts/main.py; do
  [ -e "$ROOT/$f" ] && ok "$f" || bad "$f"
done
[ $FAIL -eq 0 ] && echo "점검 끝: 실행할 수 있습니다." || echo "점검 끝: [없음] 항목을 먼저 해결하세요."
exit $FAIL
