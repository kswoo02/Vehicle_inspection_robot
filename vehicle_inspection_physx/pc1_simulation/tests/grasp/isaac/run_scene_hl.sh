#!/usr/bin/env bash
# 헤드리스 Isaac 을 켜고 시험 장면(setup_auto + 시트 평평)만 준비한다. 시험은 시작하지 않는다.
# 사용: bash tests/grasp/isaac/run_scene_hl.sh        (켜져 있는 Isaac 은 먼저 닫음)
set -u
D="$(cd "$(dirname "$0")" && pwd)"; SIM="$(cd "$D/../../.." && pwd)"; W="$(cd "$SIM/.." && pwd)"
mkdir -p "$D/logs" "$D/gn_data/snaps"
timeout 30 python3 -I "$D/mcp_exec.py" "$D/quit.py" >/dev/null 2>&1
for i in $(seq 1 90); do pgrep -f '[k]it/kit' >/dev/null || break; sleep 2; done
pgrep -f '[k]it/kit' >/dev/null && { pgrep -f '[k]it/kit' | xargs -r kill -9; sleep 5; }
nohup env ROS_DISTRO=jazzy RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DOMAIN_ID=117 \
  LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$HOME/isaacsim/exts/isaacsim.ros2.bridge/jazzy/lib" \
  "$SIM/scripts/start_isaac_jt128.sh" --no-window > "$D/logs/isaac.log" 2>&1 &
# 장면 스크립트는 kit_inject 로 들어가므로 경로 이름을 앞에 붙인 임시 파일을 보냄
TMP="$D/logs/_scene_run.py"
printf 'import builtins as _vb\n_vb.VINSP_TEST_DIR = "%s/"; _vb.VINSP_SIM = "%s/"; _vb.VINSP_LOG_DIR = "%s/logs/"\n' "$D" "$SIM" "$D" > "$TMP"
cat "$D/scene.py" >> "$TMP"
cd "$W" && timeout 900 python3 -I pc1_simulation/scripts/kit_inject.py "$TMP" --wait 420 | tail -1
echo "[hl] scene ready"
timeout 60 python3 -I "$D/mcp_exec.py" "$D/load_gn.py" | grep -a '@@'
timeout 60 python3 -I "$D/mcp_exec.py" "$D/flat_seat.py" | grep -a '@@'
timeout 30 python3 -I "$D/mcp_exec.py" "$D/seat_recook.py" | grep -a '@@'
echo "[hl] scene only ready"
