# Stretch 4 Isaac Sim Autonomous Navigation

Isaac Sim 기반 Stretch 4 로봇의 자율주행 시스템

## 1. 프로젝트 소개

본 프로젝트는 Hello Robot Stretch 4를 NVIDIA Isaac Sim에서
구동하고 ROS 2, SLAM Toolbox, Nav2를 연동하여
자율주행 기능을 구현하는 프로젝트입니다.

최종 목표는 차량 검문 및 내부 검사 자동화 시스템입니다.

## 2. 주요 구현 기능

- Stretch 4 URDF 및 USD 모델 구축
- Omni Wheel 이동 제어
- Dual LiDAR 센서 구현 및 데이터 Fusion
- Odometry 및 TF 발행
- ROS 2 Bridge 연동
- SLAM Toolbox 지도 생성
- Nav2 경로 계획 및 자율주행
- Collision Monitor 연동
- RViz2 기반 목표 위치 지정
- Watchdog 자동 정지
- 자율주행 성능 자동 테스트

## 3. 개발 환경

| Component | Version |
|---|---|
| OS | Ubuntu 24.04 |
| Simulator | NVIDIA Isaac Sim 5.1 |
| ROS 2 | Jazzy |
| System Python | 3.12 |
| Isaac Sim Python | 3.11 |
| RMW | rmw_fastrtps_cpp |
| ROS Domain ID | 116 |
| Robot | Hello Robot Stretch 4 |
| SLAM | SLAM Toolbox |
| Navigation | Nav2 |
| Visualization | RViz2 |

Isaac Sim을 실행하는 PC에는 지원되는 NVIDIA GPU와
호환 드라이버가 필요합니다.

## 4. 시스템 구조

```mermaid
flowchart TD
    A[Isaac Sim - Stretch 4]
    B[Dual LiDAR]
    C[Odometry and TF]
    D[ROS 2 Bridge]
    E[SLAM Toolbox]
    F[Nav2]
    G[RViz2]
    H[Omni Controller]

    A --> B
    A --> C
    B --> D
    C --> D
    D --> E
    D --> F
    E --> F
    E --> G
    G --> F
    F --> H
    H --> A
```

## 5. 프로젝트 폴더 구조

```text
stretch4_isaac_navigation/
├── isaac_model/
│   ├── stretch4_dual_lidar_final.usd
│   ├── stretch4.urdf
│   └── stretch4/
├── src/
│   ├── sensors/
│   ├── control/
│   └── ros2_bridge/
├── config/
│   ├── slam_toolbox.yaml
│   ├── nav2_stretch4_v5.yaml
│   └── stretch4_navigation.rviz
├── maps/
├── tests/
├── standalone_navigation.py
├── main.py
├── README.md
└── .gitignore
```

### 모듈 설명

| Module | Description |
|---|---|
| isaac_model | USD, URDF 및 Mesh 리소스 |
| sensors | LiDAR, Fusion, Odometry 처리 |
| control | Omni Wheel 제어 |
| ros2_bridge | ROS 2 데이터 송수신 |
| config | SLAM, Nav2, RViz2 설정 |
| maps | 저장된 SLAM 지도 |
| tests | 성능 검증 및 진단 |
| standalone_navigation.py | 메인 시뮬레이션 실행 |

## 6. 설치 방법

### 6.1 GitHub Repository 다운로드

실제 GitHub 저장소 주소로 변경한 뒤 실행합니다.

```bash
git clone https://github.com/OWNER/stretch4_isaac_navigation.git ~/stretch4

cd ~/stretch4
```

기존 ~/stretch4 폴더가 있다면 덮어쓰지 말고
백업하거나 별도 환경에서 설치하십시오.

현재 코드는 ~/stretch4 경로를 기준으로 구성되었을
가능성이 있으므로 실행 전 경로 검사가 필요합니다.

### 6.2 Isaac Sim 설치

NVIDIA 공식 문서를 참고하여 Isaac Sim 5.1을 설치합니다.

https://docs.isaacsim.omniverse.nvidia.com/

기본 설치 경로:

```text
~/isaacsim
```

다른 경로에 설치한 경우 실행 명령어를 수정해야 합니다.

### 6.3 ROS 2 Jazzy 설치

ROS 2 Jazzy 공식 설치 문서:

https://docs.ros.org/en/jazzy/Installation.html

ROS 2 설치 후 필요한 패키지를 설치합니다.

```bash
sudo apt update

sudo apt install -y \
    ros-jazzy-navigation2 \
    ros-jazzy-nav2-bringup \
    ros-jazzy-nav2-dwb-controller \
    ros-jazzy-slam-toolbox \
    ros-jazzy-nav2-map-server \
    ros-jazzy-nav2-rviz-plugins \
    ros-jazzy-rviz2 \
    ros-jazzy-teleop-twist-keyboard \
    ros-jazzy-rmw-fastrtps-cpp \
    python3-yaml
```

## 7. 실행 방법

각 프로그램은 별도의 터미널에서 실행합니다.

### Terminal 1 - Isaac Sim

```bash
env -u PYTHONPATH \
    -u LD_LIBRARY_PATH \
    -u AMENT_PREFIX_PATH \
    -u COLCON_PREFIX_PATH \
    -u CMAKE_PREFIX_PATH \
    ROS_DISTRO=jazzy \
    ROS_DOMAIN_ID=116 \
    RMW_IMPLEMENTATION=rmw_fastrtps_cpp \
    LD_LIBRARY_PATH="$HOME/isaacsim/exts/isaacsim.ros2.bridge/jazzy/lib" \
    ~/isaacsim/python.sh \
    ~/stretch4/standalone_navigation.py
```

### ROS 2 공통 환경 설정

이후 모든 ROS 2 터미널에서 아래 환경을 설정합니다.

```bash
source /opt/ros/jazzy/setup.bash

export ROS_DOMAIN_ID=116
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
```

동일한 로봇 시스템에 연결하는 모든 프로그램은
동일한 ROS Domain ID를 사용해야 합니다.

여러 팀원이 같은 네트워크에서 독립적으로
시뮬레이션을 실행한다면 서로 다른 Domain ID를
사용하거나 DDS 검색 범위를 분리하십시오.

### Terminal 2 - SLAM Toolbox

```bash
ros2 launch slam_toolbox online_async_launch.py \
    use_sim_time:=true \
    slam_params_file:=$HOME/stretch4/config/slam_toolbox.yaml
```

SLAM 상태 확인:

```bash
ros2 lifecycle get /slam_toolbox
```

정상 상태:

```text
active [3]
```

inactive 상태인 경우:

```bash
ros2 lifecycle set /slam_toolbox activate
```

지도 생성 확인:

```bash
ros2 topic echo /map --once --field info \
    --qos-durability transient_local
```

TF 확인:

```bash
ros2 run tf2_ros tf2_echo map base_link \
    --ros-args -p use_sim_time:=true
```

지도 및 TF가 정상적으로 출력된 이후에 Nav2를
실행합니다.

### Terminal 3 - Nav2

```bash
ros2 launch nav2_bringup navigation_launch.py \
    use_sim_time:=true \
    autostart:=false \
    use_composition:=False \
    params_file:=$HOME/stretch4/config/nav2_stretch4_v5.yaml
```

### Terminal 4 - Nav2 Lifecycle 활성화

```bash
ros2 service call \
    /lifecycle_manager_navigation/manage_nodes \
    nav2_msgs/srv/ManageLifecycleNodes \
    "{command: 0}"
```

정상 응답:

```text
success=True
```

상태 확인:

```bash
ros2 lifecycle get /controller_server
ros2 lifecycle get /planner_server
ros2 lifecycle get /bt_navigator
ros2 lifecycle get /collision_monitor
```

모든 노드가 active 상태여야 합니다.

### Terminal 5 - RViz2

저장된 RViz2 설정 실행:

```bash
rviz2 \
    -d ~/stretch4/config/stretch4_navigation.rviz \
    --ros-args -p use_sim_time:=true
```

Nav2 전용 RViz 설정을 사용하려는 경우:

```bash
rviz2 \
    -d /opt/ros/jazzy/share/nav2_bringup/rviz/nav2_default_view.rviz \
    --ros-args -p use_sim_time:=true
```

## 8. RViz2 설정

Fixed Frame: map

| Display Type | Topic |
|---|---|
| Map | /map |
| LaserScan | /scan |
| Odometry | /odom |
| TF | Automatic |
| Map | /global_costmap/costmap |
| Map | /local_costmap/costmap |
| Polygon | /local_costmap/published_footprint |
| Path | /plan |

LaserScan QoS:

- Reliability: Best Effort
- Durability: Volatile

## 9. 자율주행 실행

1. Isaac Sim에서 로봇 및 주변 환경을 확인합니다.
2. RViz2에서 지도가 표시되는지 확인합니다.
3. Nav2 Goal 도구로 목표 위치를 지정합니다.
4. 마우스를 드래그하여 목표 방향을 지정합니다.
5. 로봇의 이동과 정지 여부를 확인합니다.

일반 2D Goal Pose 도구에서 움직이지 않는 경우
Nav2 전용 Goal 도구를 사용합니다.

첫 시험은 장애물이 없는 관측된 공간에서
0.5m 정도의 짧은 거리로 진행합니다.

### 터미널에서 직접 자율주행 실행

다음 목표 좌표는 예시입니다.
현재 지도와 로봇 위치를 확인한 후 사용하십시오.

```bash
ros2 action send_goal \
    /navigate_to_pose \
    nav2_msgs/action/NavigateToPose \
    "{pose: {header: {frame_id: map}, pose: {position: {x: 0.5, y: 0.0}, orientation: {w: 1.0}}}}" \
    --feedback
```

정상 결과:

```text
error_code: 0
Goal finished with status: SUCCEEDED
```

## 10. ROS 2 Topics

| Topic | Message Type | Description |
|---|---|---|
| /clock | rosgraph_msgs/msg/Clock | Simulation time |
| /scan | sensor_msgs/msg/LaserScan | Fused LiDAR |
| /odom | nav_msgs/msg/Odometry | Robot odometry |
| /tf | tf2_msgs/msg/TFMessage | Coordinate transform |
| /map | nav_msgs/msg/OccupancyGrid | SLAM map |
| /cmd_vel | geometry_msgs/msg/Twist | Robot velocity |
| /cmd_vel_nav | geometry_msgs/msg/Twist | Navigation velocity |
| /cmd_vel_smoothed | geometry_msgs/msg/Twist | Smoothed velocity |
| /plan | nav_msgs/msg/Path | Navigation path |

## 11. TF Structure

```text
map
 └── odom
      └── base_link
```

- map -> odom: SLAM Toolbox
- odom -> base_link: Isaac Sim ROS 2 Bridge

## 12. SLAM 지도 저장

```bash
mkdir -p ~/stretch4/maps

ros2 run nav2_map_server map_saver_cli \
    -f ~/stretch4/maps/stretch4_map \
    --ros-args -p use_sim_time:=true
```

생성 파일:

```text
maps/stretch4_map.pgm
maps/stretch4_map.yaml
```

저장된 지도에서 위치를 추정하며 주행하는
Localization 모드는 별도 연동이 필요합니다.

현재 실행 절차는 SLAM Mapping 모드입니다.

## 13. 자동 테스트

```bash
python3 ~/stretch4/tests/nav2_auto_test_v4.py \
    --ros-args -p use_sim_time:=true
```

테스트 항목:

- Forward / Backward
- Left / Right
- Diagonal movement
- Rotation
- Return to start
- Position error
- Yaw error
- Stop verification

전체 테스트는 아직 통과하지 못했습니다.
기본 시연에는 RViz2 목표 지정 방식을 권장합니다.

## 14. 현재 검증 결과

검증 날짜: 2026-11-29

| Feature | Status |
|---|---|
| Dual LiDAR | Implemented |
| Odometry and TF | Tested |
| ROS 2 Bridge | Tested |
| SLAM Mapping | Tested |
| Nav2 Planning | Tested |
| Forward / Backward navigation | Passed |
| Left / Right navigation | Passed |
| Diagonal navigation | Partially tested |
| RViz2 Goal navigation | Passed |
| Stop verification | Passed on completed runs |
| Obstacle avoidance | Further testing required |

기본 자율주행 개발 기준 설정:

```text
nav2_stretch4_v5.yaml
```

- Maximum linear speed: 0.15 m/s
- Maximum angular speed: 0.3 rad/s
- XY goal tolerance: 0.1 m
- Yaw goal tolerance: 0.035 rad

완료된 일부 테스트에서 위치 오차 10cm 이내와
회전 오차 약 2~4도를 확인했습니다.

## 15. Troubleshooting

### Planner Error 202

TF 좌표 변환 오류입니다.

확인 항목:

- Simulation clock
- map -> odom
- odom -> base_link
- Goal timestamp
- SLAM lifecycle

### Planner Error 207

경로 계획 시간 초과 오류입니다.

확인 항목:

- SLAM 활성화
- /map 발행
- Global Costmap 활성화
- TF 연결

### Failed to make progress

Nav2의 진행 상태 검사기가 주행 실패를
선언한 경우입니다.

목표 근처에서의 방향 정렬이나 실제 이동 상태를
확인해야 합니다.

### Robot does not move

다음 순서대로 확인합니다.

```text
/cmd_vel_nav
    -> /cmd_vel_smoothed
    -> /cmd_vel
    -> Omni Controller
    -> /odom
```

### Duplicate ROS nodes

동일한 ROS Domain ID를 사용하는 다른 PC의
노드가 검색될 수 있습니다.

```bash
ros2 node list | sort | uniq -c
```

### Isaac Sim stops automatically

Standalone 실행 코드에는 시뮬레이션 실행 시간과
실제 시간 제한이 설정되어 있습니다.

### Model does not load

다음 항목을 확인합니다.

- USD 외부 참조 경로
- Mesh 및 Texture 파일
- 절대 경로
- Isaac Sim 설치 위치
- 심볼릭 링크

## 16. Known Limitations

- 전체 방향 자율주행 안정성 검증 미완료
- 간헐적인 Progress Checker 실패 및 복구 동작
- 전체 Footprint 충돌 검증 미완료
- LiDAR Fusion 자유 공간 정확도 검증 미완료
- 저장된 지도 기반 Localization 연동 미완료
- 다른 PC에서의 배포 재현 검증 미완료
- 실제 하드웨어 성능 검증 미완료

본 프로젝트는 시뮬레이션 개발용입니다.
실제 안전이 요구되는 환경에서 사용하지 마십시오.

## 17. Future Development

- [x] Stretch 4 simulation
- [x] ROS 2 integration
- [x] Dual LiDAR fusion
- [x] Odometry and TF
- [x] SLAM mapping
- [x] Nav2 integration
- [x] RViz2 goal navigation
- [ ] Vehicle inspection environment
- [ ] Waypoint navigation
- [ ] Manipulator inspection
- [ ] Camera and object detection
- [ ] Mobile web interface
- [ ] Second robot following
- [ ] System integration test

## 18. References

- Hello Robot: https://github.com/hello-robot
- Stretch 4 URDF: https://github.com/hello-robot/stretch4_urdf
- NVIDIA Isaac Sim: https://docs.isaacsim.omniverse.nvidia.com/
- ROS 2: https://docs.ros.org/en/jazzy/
- Nav2: https://docs.nav2.org/
- SLAM Toolbox: https://github.com/SteveMacenski/slam_toolbox

## 19. License

외부 로봇 모델 및 리소스에는 원본 프로젝트의
라이선스가 적용됩니다.

재배포 전에 각 리소스의 라이선스를 확인해야 합니다.
본 프로젝트 자체의 라이선스는 팀 협의 후 결정합니다.

