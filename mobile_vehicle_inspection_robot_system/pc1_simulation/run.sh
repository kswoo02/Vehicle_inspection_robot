#!/usr/bin/env bash
set -eo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-116}"
export RMW_IMPLEMENTATION="${RMW_IMPLEMENTATION:-rmw_fastrtps_cpp}"
ISAAC_SIM="${ISAAC_SIM:-$HOME/isaacsim}"
ROS_SETUP="${ROS_SETUP:-/opt/ros/jazzy/setup.bash}"
BRIDGE_LIB="$ISAAC_SIM/exts/isaacsim.ros2.bridge/jazzy/lib"
fail(){ echo "ERROR: $*" >&2; exit 1; }
ros_env(){ [[ -f "$ROS_SETUP" ]] || fail "ROS2 Jazzy setup missing: $ROS_SETUP"; source "$ROS_SETUP"; command -v ros2 >/dev/null || fail 'ros2 not found'; }
isaac_check(){ [[ -x "$ISAAC_SIM/python.sh" ]] || fail "Isaac Sim python.sh missing: $ISAAC_SIM (set ISAAC_SIM to installation folder)"; [[ -d "$BRIDGE_LIB" ]] || fail "Jazzy bridge libraries missing: $BRIDGE_LIB"; }
static_check(){ python3 "$ROOT/scripts/check_files.py"; }
case "${1:-sim}" in
  sim) static_check; isaac_check; exec env -u PYTHONPATH -u LD_LIBRARY_PATH -u AMENT_PREFIX_PATH -u COLCON_PREFIX_PATH -u CMAKE_PREFIX_PATH ROS_DISTRO=jazzy LD_LIBRARY_PATH="$BRIDGE_LIB" "$ISAAC_SIM/python.sh" "$ROOT/main.py" ;;
  check) static_check; isaac_check; ros_env; for pkg in slam_toolbox nav2_bringup nav2_msgs rviz2 rmw_fastrtps_cpp; do ros2 pkg prefix "$pkg" >/dev/null || fail "Missing ROS package: $pkg"; done; command -v nvidia-smi >/dev/null && nvidia-smi -L || echo 'WARNING: NVIDIA GPU/driver not detected'; echo 'Environment checks passed (not a runtime test).' ;;
  static) static_check ;;
  slam) ros_env; exec ros2 launch slam_toolbox online_async_launch.py use_sim_time:=true slam_params_file:="$ROOT/config/slam_toolbox.yaml" ;;
  nav) ros_env; exec ros2 launch nav2_bringup navigation_launch.py use_sim_time:=true autostart:=false use_composition:=False params_file:="$ROOT/config/nav2_stretch4_v5.yaml" ;;
  activate) ros_env; exec ros2 service call /lifecycle_manager_navigation/manage_nodes nav2_msgs/srv/ManageLifecycleNodes '{command: 0}' ;;
  rviz) ros_env; RVIZ="$(ros2 pkg prefix nav2_bringup)/share/nav2_bringup/rviz/nav2_default_view.rviz"; [[ -f "$RVIZ" ]] || fail "RViz config missing: $RVIZ"; exec rviz2 -d "$RVIZ" --ros-args -p use_sim_time:=true ;;
  status) ros_env; ros2 node list; ros2 topic list ;;
  teleop) ros_env; exec ros2 run teleop_twist_keyboard teleop_twist_keyboard ;;
  *) echo 'Usage: bash run.sh {sim|static|check|slam|nav|activate|rviz|status|teleop}' >&2; exit 2 ;;
esac
