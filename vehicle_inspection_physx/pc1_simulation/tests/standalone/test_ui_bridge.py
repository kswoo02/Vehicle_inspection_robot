"""isaac_ui_bridge.py 순수 계산 시험 (omni 없이). 실행: python3 -I /home/rokey/Downloads/Vehicle_inspection_robot-main/vehicle_inspection_physx_grip/pc1_simulation/tests/standalone/test_ui_bridge.py"""
import asyncio
import math
import os
import sys
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "..", "..", "ros2_bridge", "isaac_ui_bridge.py"), encoding="utf-8").read()
M = {"__name__": "isaac_ui_bridge_test"}
exec(compile(src, "isaac_ui_bridge.py", "exec"), M)
VehicleFrame, door_zone, yolo_confs, retrieval_reason, nearest, seat_zone, rf_events = (M[k] for k in (
    "VehicleFrame", "door_zone", "yolo_confs", "retrieval_reason", "nearest", "seat_zone", "rf_events"))


def close(a, b, tol=1e-6):
    return all(abs(x - y) < tol for x, y in zip(a, b))


def test_vehicle_frame():
    # 이번 장면과 같은 배치: 차 중심 (2.2, -7.9), 앞 = 월드 +y
    vf = VehicleFrame((2.2, -7.9), (0, 1))
    assert close(vf.xy((2.2, -6.9)), (0.0, 1.0))           # 앞 1 m
    assert close(vf.xy((1.2, -7.9)), (-1.0, 0.0))          # 월드 -x = 차 왼쪽
    assert vf.yaw_deg(math.pi / 2) == 0.0                  # 차 앞을 봄
    assert vf.yaw_deg(0.0) == 90.0                         # 월드 +x = 차 오른쪽 (시계 방향 +90)
    # 돌아간 차에서도
    vf2 = VehicleFrame((0, 0), (1, 1))
    x, y = vf2.xy((1, 1))
    assert abs(x) < 1e-9 and abs(y - math.sqrt(2)) < 1e-9


def test_door_zone():
    vf = VehicleFrame((2.2, -7.9), (0, 1))
    hA1, hA0 = (1.1, -7.17), (1.2, -8.22)                  # 5회차 라이다 측정 경첩 (A쪽 앞/뒤)
    hB0, hB1 = (3.28, -8.29), (3.16, -7.04)
    assert door_zone(vf, hA1, [hA0, hA1]) == "IN-LF"
    assert door_zone(vf, hA0, [hA0, hA1]) == "IN-LR"
    assert door_zone(vf, hB0, [hB0, hB1]) == "IN-RR"
    assert door_zone(vf, hB1, [hB0, hB1]) == "IN-RF"
    # 같은 쪽 문이 하나만 보일 때는 차 중심 기준
    assert door_zone(vf, hA1, []) == "IN-LF" and door_zone(vf, hA0, []) == "IN-LR"


def test_seat_zone():
    vf = VehicleFrame((2.2, -7.9), (0, 1))
    # 5회차 YOLO+깊이로 찾은 생수 위치 -> 장면 설정의 좌석과 같아야 함
    assert seat_zone(vf.xy((1.793, -7.753))) == "IN-LF"     # 운전석
    assert seat_zone(vf.xy((1.843, -8.701))) == "IN-LR"     # 좌측 뒷좌석 (A0)
    assert seat_zone(vf.xy((2.608, -7.750))) == "IN-RF"     # 조수석 (B0 = 뒷문으로 보고 집음)
    assert seat_zone(vf.xy((2.559, -8.700))) == "IN-RR"     # 우측 뒷좌석 (B1 = 앞문으로 보고 집음)


def test_rf_events():
    vf = VehicleFrame((2.2, -7.9), (0, 1))
    seen = []
    dets = [{"class": "dagger", "level": "danger", "confidence": 0.91},
            {"class": "water_bottle", "level": "safe", "confidence": 0.86},
            {"class": "sunfuel", "level": "danger", "confidence": 0.72},
            {"class": "unknown_cls", "level": "safe", "confidence": 0.9}]
    obs = [{"item_class": "water_bottle", "position_world_m": [1.80, -7.75, 0.66]},
           {"item_class": "dagger", "position_world_m": [2.56, -8.70, 0.60]}]
    ev = rf_events(dets, obs, vf, "IN-LF", seen)
    by = {e["item"]: e for e in ev}
    assert set(by) == {"도검류", "생수", "썬연료"}                      # 모르는 클래스는 뺀다
    assert by["도검류"]["grade"] == "위험" and by["도검류"]["zone"] == "IN-RR"   # 위치가 있으면 물품 좌석
    assert by["생수"]["grade"] == "정상" and by["생수"]["zone"] == "IN-LF"
    assert by["썬연료"]["zone"] == "IN-LF" and by["썬연료"]["pos"] is None      # 위치 없으면 지금 보는 문의 좌석
    # 같은 물품을 다음 프레임(또는 다른 문)에서 또 봐도 다시 보내지 않음
    again = rf_events(dets[:3], [{"item_class": "water_bottle", "position_world_m": [1.82, -7.74, 0.66]},
                                 {"item_class": "dagger", "position_world_m": [2.55, -8.71, 0.60]}], vf, "IN-LF", seen)
    assert again == []
    # 위치 없는 위험물은 다른 문(좌석)에서 보이면 따로 기록
    other = rf_events([dets[2]], [], vf, "IN-RF", seen)
    assert [e["zone"] for e in other] == ["IN-RF"]


def test_parsers():
    assert yolo_confs("2 instances: water_bottle:0.86, water_bottle:0.77") == [0.86, 0.77]
    assert yolo_confs("0 instances:") == [] and yolo_confs(None) == []
    assert retrieval_reason("집기 자세 없음 [(10.0, ...)]") == "도달 불가"
    assert retrieval_reason("잡기 확인 실패 {...}") == "파지 실패"
    assert retrieval_reason("넣기 실패(회수 위치 이동 실패), 제자리에 돌려놓음=True") == "도달 불가"
    assert nearest([("a", (0, 0)), ("b", (1, 0))], (0.95, 0.02)) == "b"
    assert nearest([("a", (0, 0))], (0.5, 0)) is None


def test_playback_preserves_pending_mission():
    class Timeline:
        playing = True
        sim_time = 0

        def is_playing(self):
            return self.playing

        def pause(self):
            self.playing = False

        def play(self):
            self.playing = True

        async def next_frame(self):
            await asyncio.sleep(0)
            if self.playing:
                self.sim_time += 1

        async def wait(self, predicate, timeout, poll):
            deadline = self.sim_time + timeout
            while not predicate():
                if self.sim_time >= deadline:
                    return False
                for _ in range(poll):
                    await self.next_frame()
            return True

    async def check():
        timeline = Timeline()
        events = []
        confirmed = asyncio.Event()

        def report(**event):
            events.append(event)
            confirmed.set()

        playback = M["InspectionPlayback"](
            timeline, timeline.next_frame, timeline.wait, lambda: timeline.sim_time, report,
        )
        task = asyncio.create_task(playback.wait(lambda: timeline.sim_time >= 5, timeout=6))
        await asyncio.sleep(0)
        playback.request(True, 1)
        await asyncio.wait_for(confirmed.wait(), 1)
        at_pause = timeline.sim_time
        playback.request(False, 0)
        for _ in range(12):
            await asyncio.sleep(0)
        assert timeline.sim_time == at_pause and not task.done()
        playback.request(False, 2)
        assert await asyncio.wait_for(task, 1)
        assert timeline.sim_time == 5
        assert events == [
            {"type": "playback", "paused": True, "revision": 1},
            {"type": "playback", "paused": False, "revision": 2},
        ]

    asyncio.run(check())


def test_playback_command_during_inspection_start():
    poster = M["RosPoster"].__new__(M["RosPoster"])
    poster.B = {"iid": None}
    poster._on_cmd(SimpleNamespace(data='{"cmd":"pause","inspection_id":7,"revision":1}'))
    assert poster.B["pending_playback"] == (7, True, 1)
    poster._on_cmd(SimpleNamespace(data='{"cmd":"resume","inspection_id":7,"revision":2}'))
    poster._on_cmd(SimpleNamespace(data='{"cmd":"pause","inspection_id":7,"revision":1}'))
    assert poster.B["pending_playback"] == (7, False, 2)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
    print("ALL OK")
    sys.exit(0)
