# 누락 리소스

원본 ZIP에 아래 URDF 메시가 없습니다. 기존 절대 경로를 URDF 기준 `meshes/` 상대 경로로 변경했지만 파일을 별도로 확보해야 합니다. URDF 로딩 방식에 따라 절대 경로 또는 package URI 변환이 추가로 필요할 수 있습니다. 기존 USD 모델은 바이트 단위로 보존했습니다.

- `meshes/SE4_francis/meshes/arm_l0_collision_link.STL`
- `meshes/SE4_francis/meshes/arm_l0_link.STL`
- `meshes/SE4_francis/meshes/arm_l1_collision_link.STL`
- `meshes/SE4_francis/meshes/arm_l1_link.STL`
- `meshes/SE4_francis/meshes/arm_l2_collision_link.STL`
- `meshes/SE4_francis/meshes/arm_l2_link.STL`
- `meshes/SE4_francis/meshes/arm_l3_collision_link.STL`
- `meshes/SE4_francis/meshes/arm_l3_link.STL`
- `meshes/SE4_francis/meshes/arm_l4_collision_link.STL`
- `meshes/SE4_francis/meshes/arm_l4_link.STL`
- `meshes/SE4_francis/meshes/base_collision_link.STL`
- `meshes/SE4_francis/meshes/base_link.STL`
- `meshes/SE4_francis/meshes/gripper_camera_collision_link.STL`
- `meshes/SE4_francis/meshes/gripper_camera_link.STL`
- `meshes/SE4_francis/meshes/head_collision_link.STL`
- `meshes/SE4_francis/meshes/head_link.STL`
- `meshes/SE4_francis/meshes/lift_collision_link.STL`
- `meshes/SE4_francis/meshes/lift_link.STL`
- `meshes/SE4_francis/meshes/mast_collision_link.STL`
- `meshes/SE4_francis/meshes/mast_link.STL`
- `meshes/SE4_francis/meshes/tool_attachment_site_collision_link.STL`
- `meshes/SE4_francis/meshes/tool_attachment_site_link.STL`
- `meshes/SE4_francis/meshes/wheel_0_collision_link.STL`
- `meshes/SE4_francis/meshes/wheel_0_link.STL`
- `meshes/SE4_francis/meshes/wheel_1_collision_link.STL`
- `meshes/SE4_francis/meshes/wheel_1_link.STL`
- `meshes/SE4_francis/meshes/wheel_2_collision_link.STL`
- `meshes/SE4_francis/meshes/wheel_2_link.STL`
- `meshes/SE4_francis/meshes/wrist_aruco_collision_link.STL`
- `meshes/SE4_francis/meshes/wrist_aruco_link.STL`
- `meshes/SE4_francis/meshes/wrist_collision_link.STL`
- `meshes/SE4_francis/meshes/wrist_link.STL`
- `meshes/SE4_francis/meshes/wrist_pitch_collision_link.STL`
- `meshes/SE4_francis/meshes/wrist_pitch_link.STL`
- `meshes/SE4_francis/meshes/wrist_reflector_collision_link.STL`
- `meshes/SE4_francis/meshes/wrist_reflector_link.STL`
- `meshes/SE4_francis/meshes/wrist_roll_collision_link.STL`
- `meshes/SE4_francis/meshes/wrist_roll_link.STL`
- `meshes/SE4_francis/meshes/wrist_yaw_collision_link.STL`
- `meshes/SE4_francis/meshes/wrist_yaw_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/aruco_fingertip_left_collision_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/aruco_fingertip_left_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/aruco_fingertip_right_collision_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/aruco_fingertip_right_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/gripper_finger_left_collision_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/gripper_finger_left_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/gripper_finger_right_collision_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/gripper_finger_right_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/gripper_fingertip_left_collision_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/gripper_fingertip_left_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/gripper_fingertip_right_collision_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/gripper_fingertip_right_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/quick_connect_interface_collision_link.STL`
- `meshes/SE4_tools/eoa_wrist_dw4_tool_sg4/meshes/quick_connect_interface_link.STL`

원본 README의 `config/stretch4_navigation.rviz`도 ZIP에 없습니다. Nav2 기본 RViz 설정을 사용하세요. USD 내부 참조 및 Isaac Sim 런타임은 검증하지 못했습니다.
