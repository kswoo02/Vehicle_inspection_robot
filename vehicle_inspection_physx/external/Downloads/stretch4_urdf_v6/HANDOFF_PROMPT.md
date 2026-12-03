로봇 에셋을 아래 파일로 교체해 줘. 값은 이미 Isaac Sim 5.1에서 측정해 확정했으니
다시 계산하거나 튜닝하지 말고, 파일을 그대로 가져다 쓰고 검증 스크립트로 확인만 해.

## 이미 만들어진 파일 (이 PC)
/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/stretch4_urdf_v6/  (같은 내용: /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/stretch4_urdf_v6_omni.zip)
- usd/stretch4_sg4_omni.usd    로봇 통짜 USD. 질량 보정 + 옴니휠 롤러 48개 + 확정 게인 포함
- urdf/stretch4_sg4_omni.urdf  같은 로봇 URDF (Lula용. 링크·관절 이름은 원본과 같음)
- scripts/omni_gains.py        확정 게인 (유일한 기준)
- scripts/check_asset.py       에셋 검증 (8개 항목, 마지막 줄 RESULT PASS)
- scripts/test_omni_drive.py   HolonomicController 주행 예시 (설정값 그대로 복사해서 쓸 것)
- README.md                    근거와 측정값

## 할 일 (순서대로)
1. 검증부터: `cd ~ && ~/isaacsim/python.sh /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/stretch4_urdf_v6/scripts/check_asset.py`
   RESULT PASS가 아니면 멈추고 출력을 보고해.
   (stretch_safe/ 폴더 안에서 실행하면 그 폴더의 profile.py가 표준 모듈을 가려서 Isaac Sim이 깨진다)
2. 프로젝트에서 로봇을 불러오는 곳을 바꿔:
   URDF import 대신 add_reference_to_stage("/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/stretch4_urdf_v6/usd/stretch4_sg4_omni.usd"(절대경로), "/World/stretch")
   - articulation root: /World/stretch/base_footprint, 관절 prim: /World/stretch/joints/<이름>
   - 예전 경로를 하드코딩한 곳(게인 설정, 센서 부착, 충돌 필터)을 모두 바꿔.
3. 게인 설정 코드(set_joint_drives.py, config.Drives)는 USD에 덮어쓰지 말고 끄거나,
   시작할 때 omni_gains.py 값과 같은지 비교만 하게 바꿔.
4. DOF가 13개에서 61개로 늘어난다(롤러 48개).
   - 모든 관절 명령은 joint_indices를 지정해서 주고, 롤러에는 명령을 주지 마.
   - Lula URDF 경로는 urdf/stretch4_sg4_omni.urdf로 바꾸고, 롤러는 cspace에 넣지 마
     (cspace에 없는 관절은 0으로 고정된 관절로 취급되므로 경고가 나와도 무시).
5. 베이스:
   - fix_base를 풀어.
   - 이동은 test_omni_drive.py의 HolonomicController 설정을 그대로 써
     (mecanum_angles -90, linear_gain 1.5, angular_gain -0.0908, max_linear_speed 1.0).
   - 프로젝트 규칙(가속 0.25 m/s², 회전 2.0 rad/s², 최고 0.3 m/s)은 컨트롤러에 넣는 명령에 적용하고,
     도착 위치는 피드백으로 보정해(실제 이동량은 명령의 92~98%).
   - 바닥 접촉 판정에서 바퀴 링크 대신 롤러 링크(wheel_N_roller_*)를 봐.
6. 리프트를 움직인 뒤에는 오차가 5 mm 이하가 될 때까지 기다리고 팔을 움직여.
7. 원본 맵(korean_checkpoint(1).usda)은 sublayer 참조만 하고 절대 저장하지 마.
8. 교체한 뒤 이동·리프트 속도, 넘어짐, 손목 처짐을 다시 측정해서 교체 전과 비교해 보고해.
   (교체 전 에셋은 질량 오류로 총 81.6 kg, 그리퍼 끝에 가짜 4 kg이 있었다)
