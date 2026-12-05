# [진단 2026-12-05, 시험 쪽만] cap_diag.py 로 저장한 손목 프레임마다: (1) 프레임 T_wc 와 Isaac 정답 카메라 비교, (2) 정답 캔 중심을 사진에 투영한 픽셀,
#   (3) YOLO 마스크 / 빨간 픽셀 -> 깊이로 되돌린 월드 점 중앙값과 정답 비교. 어느 단계에서 0.5 m 가 생기는지 가름.
import builtins, numpy as np, json
from pc1_simulation.sensors import perception as P
g = builtins.AUTO_NS; M = g["serve_door"].__globals__; A = M["AUTO"]
fx, fy, cx, cy = P.intrinsics("wrist")
out = []
for k, r in enumerate(builtins.CAP_LOG):
    if "wrist" not in r or "can_o" not in r:
        continue
    w = r["wrist"]; T = w["T_wc"]; Tgt = r["T_gt_anchor"] @ A["geo"]["wcam_rel"]
    c_true = r["can_o"] + 0.06 * r["can_a"]
    L = np.linalg.inv(T) @ np.r_[c_true, 1.0]
    pix = [round(fx * L[0] / L[2] + cx, 1), round(fy * L[1] / L[2] + cy, 1)] if L[2] > 0 else None
    rgb = w["rgb"][..., :3].astype(int)
    red = (rgb[..., 0] > 120) & (rgb[..., 1] < 70) & (rgb[..., 2] < 70)
    e = dict(k=k, t=round(r["t"], 1), state=r["state"], base=[round(float(v), 3) for v in r["base"]],
             wyaw=round(r["q"]["wrist_yaw_joint"], 3), wpitch=round(r["q"]["wrist_pitch_joint"], 3),
             dT_pos_mm=round(float(np.linalg.norm(T[:3, 3] - Tgt[:3, 3])) * 1000, 1), dT_z=round(float(T[:3, 2] @ Tgt[:3, 2]), 5),
             truth_px=pix, red_n=int(red.sum()))
    if red.sum():
        vv, uu = np.nonzero(red); e["red_px"] = [round(float(uu.mean()), 1), round(float(vv.mean()), 1)]
        Pw, _ = P._backproject(red, w["depth"], T, "wrist")
        if len(Pw): e["red_world"] = np.round(np.median(Pw, 0), 3).tolist(); e["red_err_mm"] = round(float(np.linalg.norm(np.median(Pw, 0)[:2] - c_true[:2])) * 1000, 1)
    try:
        ms = P.item_masks_yolo(dict(rgb=w["rgb"], depth=w["depth"], T_wc=T))
        for c, lst in ms.items():
            for m in lst:
                Pw, _ = P._backproject(m, w["depth"], T, "wrist")
                vv, uu = np.nonzero(m)
                e.setdefault("yolo", []).append(dict(cls=c, px=[round(float(uu.mean()), 1), round(float(vv.mean()), 1)], n=int(m.sum()),
                                                      world=np.round(np.median(Pw, 0), 3).tolist() if len(Pw) else None,
                                                      err_mm=round(float(np.linalg.norm(np.median(Pw, 0)[:2] - c_true[:2])) * 1000, 1) if len(Pw) else None))
    except Exception as ex:
        e["yolo_err"] = str(ex)[:120]
    e["truth"] = np.round(c_true, 3).tolist()
    out.append(e)
json.dump(out, open(builtins.VINSP_TEST_DIR + "/gn_data/cap_diag.json" if hasattr(builtins, "VINSP_TEST_DIR") else VINSP_TEST_DIR + "gn_data/cap_diag.json", "w"), indent=1)
for e in out: print("@@", json.dumps(e, ensure_ascii=False))
