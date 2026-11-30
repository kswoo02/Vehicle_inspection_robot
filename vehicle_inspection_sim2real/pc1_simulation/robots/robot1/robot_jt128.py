"""Stretch 4 (v6 본체) 에 Hesai JT128 2개를 단다 (Isaac Sim 5.1 RTX OmniLidar).

- 장착: v6 USD 의 lidar_left_link / lidar_right_link (공식 URDF 프레임) 아래에 OmniLidar 를 자식으로 만든다.
  링크가 움직이면 센서도 같이 움직인다. 센서 +Z = 회전축 = 반구 중심 방향 = 링크 +Z.
- 본체 USD(질량·롤러·게인)는 건드리지 않는다. 센서 프림은 메모리 스테이지에만 더한다.
"""
from pc1_simulation.config import paths as P
from pc1_simulation.sensors import jt128_config as J


def attach(stage, mounts=None, name="JT128"):
    """반환 {side: OmniLidar 프림 경로}."""
    import omni.kit.commands
    from pxr import Gf, UsdGeom
    mounts = mounts or P.LIDAR_MOUNTS
    attrs = J.omni_lidar_attrs()
    out = {}
    for side, link in mounts.items():
        if not stage.GetPrimAtPath(link):
            raise RuntimeError("라이다 장착 프레임 없음: %s (v6 로봇 USD 를 먼저 장면에 넣을 것)" % link)
        _, prim = omni.kit.commands.execute(
            "IsaacSensorCreateRtxLidar", path=name, parent=link, config=None,
            translation=Gf.Vec3d(0, 0, 0), orientation=Gf.Quatd(1, 0, 0, 0))
        if prim is None or not prim.IsValid() or prim.GetTypeName() != "OmniLidar":
            raise RuntimeError("OmniLidar 생성 실패: %s" % link)
        missing = []
        for k, v in attrs.items():
            a = prim.GetAttribute(k)
            if a and a.IsValid():
                a.Set(v)
            else:
                missing.append(k)
        if missing:
            raise RuntimeError("OmniLidar 속성 없음 (스키마 확인): %s" % missing[:5])
        UsdGeom.Imageable(prim).MakeVisible()
        out[side] = str(prim.GetPath())
    return out
