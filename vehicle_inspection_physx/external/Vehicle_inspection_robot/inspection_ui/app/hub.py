"""WebSocket 연결 관리: 브라우저(/ws)와 로봇(/ws/robot)."""
from fastapi import WebSocket


class Hub:
    def __init__(self) -> None:
        self.browsers: set[WebSocket] = set()
        self.robots: set[WebSocket] = set()

    @staticmethod
    async def _send_all(group: set[WebSocket], msg: dict) -> None:
        for ws in list(group):
            try:
                await ws.send_json(msg)
            except Exception:  # 끊긴 연결은 조용히 정리
                group.discard(ws)

    async def broadcast(self, msg: dict) -> None:
        """브라우저 전체에 진행 상황·알림 전송."""
        await self._send_all(self.browsers, msg)

    async def send_robot(self, cmd: dict) -> None:
        """로봇 쪽(가짜 로봇·ros_bridge)에 start/stop/resume 명령 전송."""
        await self._send_all(self.robots, cmd)
