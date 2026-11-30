# ROS 2 환경 설정 (ros_bridge 실행 전에 source 할 것)
#   source /opt/ros/jazzy/setup.bash
#   source config/ros_env.sh
# 경로는 이 스크립트 위치 기준이라 저장소를 어디에 두어도 동작한다.
_INSPECTION_CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

export ROS_DOMAIN_ID=115
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export FASTRTPS_DEFAULT_PROFILES_FILE="${_INSPECTION_CONFIG_DIR}/fastrtps_profile.xml"

echo "ROS_DOMAIN_ID=${ROS_DOMAIN_ID}"
echo "RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION}"
echo "FASTRTPS_DEFAULT_PROFILES_FILE=${FASTRTPS_DEFAULT_PROFILES_FILE}"
unset _INSPECTION_CONFIG_DIR
