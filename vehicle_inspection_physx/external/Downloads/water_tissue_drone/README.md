# 검문 물품 에셋 (Isaac Sim)

| 파일 | 물품 | 등급 | 크기 (mm) | 질량 | 마찰 (정/동) | 충돌체 |
|---|---|---|---|---|---|---|
| `water_bottle.usda` | 생수 500ml | normal | Ø65 × 210 | 0.52 kg | 0.8 / 0.7 | 원기둥 3개 |
| `tissue_roll.usda` | 두루마리 휴지 (한 장 풀림) | normal | Ø100 × 95 (심지 Ø42) | 0.11 kg | 0.9 / 0.8 | 속 빈 링 (박스 16조각) |
| `mini_drone.usda` | 소형 드론 (팔·프로펠러 펼친 쿼드콥터) | caution | 약 300 × 348 × 68 (몸통 130 × 62 × 42) | 0.249 kg | 0.7 / 0.6 | 몸통·짐벌·팔·모터·다리·프로펠러 원판 |

- 단위 m, Z-up, 각 에셋의 원점은 **바닥면 중심**
- 루트 prim에 RigidBody, Mass, PhysX 솔버 반복(위치 32 / 속도 4) 설정
- 충돌체는 `Collisions/` 아래에 있고 purpose=guide라서 렌더링되지 않음 (보이는 모델은 `Visuals/`)
- 시맨틱 라벨: `water_bottle` / `tissue_roll` / `mini_drone` (Replicator 합성 데이터에 바로 사용 가능)
- 커스텀 속성: `inspection:grade` (normal/caution), `inspection:label`

## RG2로 잡는 방법 (최대 110 mm)
- **생수**: 몸통 옆면 Ø65, 높이 60~120 mm 부근을 잡기. 위에서 내려오는 top-down 그립
- **두루마리 휴지**: 위에서 내려와 지름 방향(100 mm)으로 잡기. 풀린 한 장은 보이기만 하고 충돌하지 않음
  (원하면 손가락 하나를 심지 구멍에 넣고 벽(두께 29 mm)을 집는 방식도 가능)
- **드론**: 위에서 내려와 **몸통 가운데를 폭 방향(62 mm)으로** 잡기. 앞팔 접합부(x=+35 mm)와 뒷팔 접합부(x=−40 mm) 사이 구간
  · 프로펠러 원판 충돌체가 있어서 프로펠러끼리·벽과 부딪히는 것도 반영됨

## 실행
1. Isaac Sim에서 `test_scene.usda`를 열고 Play하면 바닥 위에 세 물품이 놓임
2. 기존 씬에 넣을 때는 Stage에 각 `.usda`를 Reference로 추가하거나 `spawn_items.py` 사용
3. 같은 폴더 안에서 상대경로로 참조하므로 git clone 후 경로를 고치지 않아도 됨

## 잡을 때 튀거나 미끄러질 때
- 그리퍼 손가락 쪽 마찰도 0.8 이상으로 올리기 (마찰은 두 재질의 평균값이 기본)
- Physics Scene의 time step을 120Hz 이상으로 올리기
