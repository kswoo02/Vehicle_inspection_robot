# 차량 검문 관리 (관리자 웹 UI + DB) — Isaac Sim 실내 물품 회수 연동

검문소 근무자가 브라우저로 차량 검문 로봇을 관리하는 화면과 서버입니다.
**현재는 Isaac Sim 에 구현된 "실내 물품 회수"만 화면에 남겼습니다.**
[검사 시작]을 누르면 Isaac Sim 화면에서 Stretch 가 열린 문으로 좌석의 생수를 찾아 집고, Lynx 바구니에 넣는 것을 그대로 볼 수 있습니다.

- 구현되지 않아 뺀 것: 하부 수색(4구간·오프셋·간극), 외관, 트렁크, 브라우저 데모 모드(`web/js/demo.js`), 가짜 로봇(`tools/mock_robot.py`)과 그 종단 테스트.
  이전 버전은 git `main` 브랜치에 그대로 있습니다.
- 로봇 쪽 코드: `vehicle_inspection_physx` (Isaac Sim 5.1). 브리지: `vehicle_inspection_physx/pc1_simulation/ros2_bridge/isaac_ui_bridge.py`

---

## 1. 준비물
- Isaac Sim 5.1.0 (`~/isaacsim`), MCP 확장 (`/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/tools/isaacsim-mcp-server`)
- 로봇 코드 `~/door_opening` 과 에셋 `/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Downloads/...` (`~/door_opening/STATUS_20261129.md` 참고), YOLO venv `/home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/.venv_yolo`
- Python 3.10+, 브라우저

## 2. 설치 (처음 한 번)
저장소 루트에서 실행합니다.
```bash
cd vehicle_inspection_physx/external/Vehicle_inspection_robot/inspection_ui
python3 -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
```

## 3. 한 번에 켜기
앞 단계에서 이동한 UI 폴더에서 실행합니다.
```bash
bash tools/start_isaac_ui.sh
```
1. UI 서버 (`:8000`, 로그 `data/logs/server.log`)
2. Isaac Sim (화면 있음, MCP `:8766`) — 이미 켜져 있으면 그대로 씀
3. Isaac 안에 브리지 넣기 → 장면 생성(맵·차·Stretch·Lynx·생수) → Isaac 화면 카메라를 차 위로 → 재생 → **Stretch 머리 라이다로 차·열린 문을 찾으면 "차량 정차"를 서버에 보냄**

Isaac 을 직접 켰다면 Isaac 의 Script Editor 에서:
```python
exec(open('/home/rokey/door_opening/ui/isaac_ui_bridge.py').read())
print(UI_BRIDGE['status'])
```

## 4. 브라우저에서 검사
- <http://localhost:8000/> (다른 PC: `http://<서버 IP>:8000/`)
- 오른쪽 위 **서버 연결됨**, 왼쪽 **차량 정차: 정차 확인** 이 보이면 준비 끝
- 차량번호 입력 → **신원 확인 완료**, **하차 확인** 체크 → **검사 시작**
- Isaac 화면: Stretch 가 문마다 손목 카메라로 실내를 보고(YOLO) 생수를 집어 Lynx 바구니에 넣고, 차 끝을 돌아 반대편 문도 처리
- 화면(진행 상황): 두 로봇 위치(차량 기준, 5 Hz), 상태, 좌석별 탐색 여부, 발견/회수/회수 실패 개수, 이벤트 기록
- 라이다 화면에서 현재 경로와 민코프스키 합으로 확장한 장애물 영역을 확인할 수 있습니다. 라이다 화면이나 촬영 사진은 더블클릭하면 확대됩니다.
- **검사 중단**을 누르면 현재 검문이 중단으로 기록되고 Isaac 브리지가 진행 중인 미션을 종료합니다.
- 끝나면 결과 팝업: 좌석별 손목 카메라 사진(빨간색 = YOLO 마스크), 물품별 회수 결과 → **통과**
- 조치가 끝나면 브리지가 장면을 새로 만들고 다시 정차를 확인 → 다음 차량 검사 가능
- 시간: 시뮬레이션 약 12 분 (실제 시간 약 15~20 분, CPU 물리 + 레이캐스트)

## 5. 화면과 Isaac 의 연결 (브리지가 보내는 것)
| 서버 이벤트 | Isaac 에서 나오는 곳 |
|---|---|
| `vehicle` stopped | 재생 후 Stretch 머리 라이다(PhysX 레이캐스트) 점으로 차 옆면·열린 문을 찾음 |
| `state` robot1/robot2 | `mission()` 의 상태(AUTO["state"]), Lynx 모드, 주요 로그(문 선택, YOLO 결과, 집기 계획, 건너뜀) |
| `pose` | Stretch·Lynx 실제 자세 → 차량 기준 좌표 (차 중심 원점, y 앞, x 오른쪽) |
| `capture` | 손목 카메라 사진 (둘러보기 = 탐색, 잡은 직후 = 확인 촬영), PNG 업로드 |
| `detection` | YOLO+깊이로 찾은 생수. 좌석은 **물품 위치**로 정함 (뒷문으로 앞좌석 물품이 보이기도 함) |
| `retrieval` | 바구니에 넣음 = 성공, 건너뜀 = 실패(도달 불가/파지 실패), 바구니 밖 = 낙하 |
| `alert` 차체 접촉 | 차·Lynx 접촉 감시 (새 접촉 쌍이 생길 때) |
| `done` | `mission()` 끝 (완료/중단 + 사유) |

- 차량 기준 좌표의 차 중심·앞 방향은 차 USD(경첩·bbox)에서 읽습니다. **화면 표시에만** 쓰고, 로봇 제어는 `mission()` 이 센서로 계산합니다.
- 서버 → 로봇 명령은 쓰지 않습니다. 브리지가 1 s 마다 검문 목록을 보고 새로 "진행 중"이 된 검문을 실행합니다.

## 6. 구역 (실내 좌석 4곳)
| 순서 | 코드 | 이름 |
|---|---|---|
| 1 | `IN-LF` | 운전석 (좌측 앞좌석) |
| 2 | `IN-LR` | 좌측 뒷좌석 |
| 3 | `IN-RF` | 조수석 (우측 앞좌석) |
| 4 | `IN-RR` | 우측 뒷좌석 |

기준: `app/seed.py`(서버)와 `web/js/zones.js`(화면). 두 파일이 같은지 테스트가 확인합니다.
예전 하부 구역으로 만든 `data/inspection.db` 에 기록이 있으면 서버가 알려 줍니다 → `data/` 를 다른 이름으로 옮긴 뒤 다시 실행.

## 7. 운행기록
상단 **운행기록**: 차량번호·기간·등급 검색, 결과·알림·로봇 운행 기록(Stretch/Lynx 위치·상태).

## 8. 테스트
```bash
.venv/bin/pytest -q                                   # 서버 규칙·API (40개)
python3 -I ~/door_opening/tests/test_ui_bridge.py      # 브리지 좌표·좌석 매핑
```

## 9. 알려진 한계
- 좌측 뒷좌석(A0) 생수는 집기 자세가 없어 "회수 실패 · 도달 불가"로 나옵니다 (`~/door_opening/STATUS_20261129.md` 5번).
- 라이다는 실제 센서가 아니라 PhysX 레이캐스트 흉내입니다. 자기 위치·Lynx 위치는 시뮬레이션 정답을 씁니다.
- 위험 물품(위치추적기 등)은 Isaac 에 없어 위험 판정·압류 흐름은 서버 규칙으로만 남아 있습니다.

## 10. API 요약 (변경 없음)
| 방향 | 주소 | 설명 |
|---|---|---|
| 화면 → 서버 | `POST /api/inspections`, `POST /api/inspections/{id}/start` | 검문 생성·시작 (신원·하차·정차 확인 필요) |
| | `POST /api/inspections/{id}/decision` | 통과·차단 |
| | `GET /api/inspections`, `GET /api/inspections/{id}`, `GET /api/checkpoint` | 조회 |
| 로봇 → 서버 | `POST /api/events`, `POST /api/images` | 위 5번 표 |
| 서버 → 화면 | `WS /ws` | 실시간 진행 |
