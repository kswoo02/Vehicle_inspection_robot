#!/usr/bin/env bash
# Isaac Sim 5.1 (GUI + MCP 확장) 을 RTX 라이다(JT128)가 동작하는 설정으로 띄운다.
# run_isaac_sim.sh 는 그대로 두고 실행 인자만 더한다 (SimulationApp 의 enable_motion_bvh 와 같은 3개).
exec /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/tools/isaacsim-mcp-server/scripts/run_isaac_sim.sh \
  --/renderer/raytracingMotion/enabled=true \
  --/renderer/raytracingMotion/enableHydraEngineMasking=true \
  "--/renderer/raytracingMotion/enabledForHydraEngines='0'" \
  "$@"
