# PC 1 — Stretch 4 실행 안내

## 최초 1회 준비 (Ubuntu 24.04 / Isaac Sim 5.1 / ROS2 Jazzy)

- NVIDIA RTX GPU 및 호환 드라이버, Isaac Sim 5.1 standalone 설치가 필요합니다. Isaac Sim 자체는 Git에 포함하지 않습니다.
- ROS2 Jazzy를 설치한 후 아래 패키지 설치 스크립트를 실행합니다. 관리자 권한과 인터넷이 필요합니다.
- 기본 Isaac Sim 설치 위치는 `$HOME/isaacsim`입니다. 다른 위치라면 `export ISAAC_SIM=/실제/설치/경로`를 실행하는 각 터미널에 설정합니다.
- ROS2 기본 환경은 `/opt/ros/jazzy/setup.bash`입니다. 필요하면 `ROS_SETUP`으로 변경합니다.

```bash
bash scripts/install_ros_packages.sh
bash run.sh check
```

## Clone 후 실행

```bash
git clone -b ltj https://github.com/kswoo02/Vehicle_inspection_robot.git
cd Vehicle_inspection_robot/mobile_vehicle_inspection_robot_system/pc1_simulation
bash run.sh sim
```

위 명령은 이 버전이 ltj에 Push된 이후 사용 가능합니다. 이미 Clone했다면 ltj 브랜치에서 변경 사항을 확인하고 pull 하세요.

각 새 터미널에서도 위 PC1 폴더로 이동한 다음 순서대로 실행합니다. 스크립트는 자체 위치를 기준으로 경로를 계산합니다.

1. `bash run.sh sim` — Isaac Sim 실행, 센서/ROS2 브리지 준비 확인.
2. `bash run.sh slam` — SLAM Toolbox. `/slam_toolbox` active, `/map` 및 map→base_link TF 확인 후 다음 단계.
3. `bash run.sh nav` — Nav2 (원본 v5 설정, autostart false).
4. `bash run.sh activate` — Nav2 lifecycle 활성화. success=True 및 노드 active 확인.
5. `bash run.sh rviz` — 설치된 Nav2 기본 RViz 설정.

ROS2 Domain ID 기본값 116, RMW 기본값 rmw_fastrtps_cpp. 동일 시스템 PC1/PC2 모두 동일 설정 사용. 독립 실행 팀은 서로 다른 Domain ID 사용 (`export ROS_DOMAIN_ID=117` 등, 모든 관련 터미널에 동일 적용). 별도의 ROS 터미널에서는 `source /opt/ros/jazzy/setup.bash` 후 동일 값을 export 합니다.

내장그래픽 노트북에서는 `bash run.sh static`만으로 Python 문법과 필수 파일 존재 여부를 검사할 수 있습니다. `bash run.sh status`는 ROS2 노드/토픽 목록을 표시합니다. 출력 리포트는 `runtime/`에 저장됩니다.

## 제한 및 검증 상태

- 기존 단일 로봇 USD 기반 자율주행 예제입니다. 차량 검사, 로봇2 추종, PC2 웹 연동은 미구현입니다.
- Isaac Sim 실제 실행, GPU 호환성, ROS2 통신, USD 내부 참조 해결은 미검증입니다. 원본에서도 전체 자동 주행 검증은 미완료입니다.
- URDF STL 메시 54개와 원본 RViz 설정 파일은 누락되어 있습니다. 현재 실행 경로는 USD를 직접 로드하며 URDF 재생성은 하지 않습니다. `docs/MISSING_RESOURCES.md` 참조.
- 원본 ZIP에는 별도의 라이선스 파일이 없습니다. 공개 저장소 Push 전에 코드/모델 재배포 권한을 확인하세요.
- 원본 문서: `docs/UPSTREAM_README.md` (과거 경로 포함). 원본 알고리즘과 설정 버전은 유지했습니다.
