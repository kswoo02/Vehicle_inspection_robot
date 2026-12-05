# [진단 2026-12-05, 시험 쪽만 / 통합 때 뺌] 처음 보기 0.5 m 위치 오차 출처: 찍는 순간의 프레임(rgb, depth, T_wc) + 그 순간 Isaac 정답(카메라 prim, 캔) 저장.
#   원본 capture 를 감싸기만 함 (판정·동작 그대로). 분석은 cap_diag_an.py.
import builtins, numpy as np, omni.usd
from pxr import UsdGeom
g = builtins.AUTO_NS; M = g["serve_door"].__globals__
if not hasattr(builtins, "CAP_ORIG"):
    builtins.CAP_ORIG = M["capture"]
builtins.CAP_LOG = []
def _gt(path):
    st = omni.usd.get_context().get_stage()
    return np.array(UsdGeom.Xformable(st.GetPrimAtPath(path)).ComputeLocalToWorldTransform(0)).T
async def capture_diag(names=("head", "wrist"), frames=6):
    fr = await builtins.CAP_ORIG(names, frames)
    try:
        A = M["AUTO"]; p = A["geo"]["wcam_anchor"]
        rec = dict(t=float(A.get("t", 0)), state=A.get("state"), T_gt_anchor=_gt(p), q=dict(M["q_named"]()), base=tuple(M["base_pose2d"]()))
        for n in names:
            if n in fr:
                rec[n] = dict(T_wc=np.array(fr[n]["T_wc"]), depth=np.array(fr[n]["depth"]), rgb=np.array(fr[n]["rgb"]))
        if "truth" in g:
            o, a = g["truth"](); rec["can_o"], rec["can_a"] = np.array(o, float), np.array(a, float)   # 캔 밑면 중심, 축
        builtins.CAP_LOG.append(rec)
    except Exception as e:
        print("cap_diag err", e)
    return fr
for f in (M, g):
    if "capture" in f: f["capture"] = capture_diag
print("@@ cap_diag on", M["capture"].__name__)
