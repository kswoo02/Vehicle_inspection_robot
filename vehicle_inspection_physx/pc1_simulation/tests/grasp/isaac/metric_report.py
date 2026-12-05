"""[지표 2026-12-05 사용자 "3가지만 보여주면"] 성능 지표 그림 3개 (+ 짧은 요약 md).
  ① 성공 횟수 3가지: 잡기 성공 (50 mm 이상 + 1 m 후진 뒤 손 안) / 운반 유지 (Lynx 부를 때까지 손 안) / 바구니 안 (원본 handover 평가, Isaac 정답)
  ② 물품 기울기: 쥔 순간부터 바구니에 놓기 직전(place 단계 시작)까지 캔 축의 수직 기울기 [°], 0.1 s 기록 (Isaac 정답)
  ③ 잡을 때 오차: 검출 오차 = 잡기 직전 잰 물품 중심 - 실제 중심 [mm], 잡는 점 오차 = 쥔 순간 손 중심 - 계획한 잡는 점 [mm]
     (오차율 = 오차 / 캔 지름 64.4 mm)
사용: python3 -I metric_report.py <seat_split.json> <base_watch.json> <out_prefix>"""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams["font.family"] = "NanumGothic"; plt.rcParams["axes.unicode_minus"] = False
F, BW, OUT = sys.argv[1:4]
d = json.load(open(F)); S = json.load(open(BW))["s"]
rows = [r for r in d["rows"] if r.get("t_sim")]
DIA, HALF_L = 0.0644, 0.099
def nm(r):
    return ("B " if r["spot"][0] > 1.6 else "A ") + ("앞" if r["door"] == "front" else "뒤")
res = []
for r in rows:
    t0, t1 = r["t_sim"]; seg = [s for s in S if t0 <= s[0] <= t1]
    dm = r.get("drive1m") or {}; c = r.get("call") or {}; cc = c.get("call") or {}
    grasp = bool((r.get("lifted_mm") or 0) >= 50 and dm.get("held_after"))
    carry = bool(grasp and cc.get("held_flag"))
    inb = bool(c.get("in_basket"))
    # ② 기울기: 첫 쥠(held True) ~ place 시작 전
    i0 = next((k for k, s in enumerate(seg) if s[9]), None)
    tilt = []
    if i0 is not None:
        for s in seg[i0:]:
            if s[1] == "place":
                break
            if s[6] is not None:
                tilt.append((s[0] - seg[i0][0], s[6][3], s[1]))
    # ③ 오차: 마지막으로 실행한 시도 (잡은 시도)
    tr = [t for t in r.get("tries", []) if isinstance(t.get("plan_grasp_w"), list)]
    det = grip = None
    if tr:
        t = tr[-1]; o = np.array(t["truth_at_plan"]["o"]); a = np.array(t["truth_at_plan"]["a"])
        det = float(np.linalg.norm(np.array(t["item_est_c3"]) - (o + HALF_L * a))) * 1000
        sc = next((s for s in seg if s[1] == "lift_out" and len(s) > 10 and s[10]), None)   # 쥔 직후 (들기 시작 첫 기록)
        if sc is not None:
            grip = float(np.linalg.norm(np.array(sc[10]) - np.array(t["plan_grasp_w"]))) * 1000
    res.append(dict(name=nm(r), spot=r["spot"], grasp=grasp, carry=carry, inb=inb, tries=sum(1 for t in r.get("tries", []) if t.get("plan")), tilt=tilt, det=det, grip=grip, why=r.get("why")))
N = len(res)
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
# ①
k = [sum(x[f] for x in res) for f in ("grasp", "carry", "inb")]
b = ax[0].bar(["잡기 성공", "운반 유지\n(Lynx 호출까지)", "바구니 안"], k, color=["tab:blue", "tab:purple", "tab:green"])
for bi, v in zip(b, k):
    ax[0].text(bi.get_x() + bi.get_width() / 2, v + 0.05, "%d / %d" % (v, N), ha="center", fontsize=12)
ax[0].set_ylim(0, N + 0.8); ax[0].set_ylabel("횟수"); ax[0].set_title("① 성공 횟수 (자리 %d곳, 각 1회, 시도 총 %d번)" % (N, sum(x["tries"] for x in res)))
# ②
for x in res:
    if x["tilt"]:
        tt = np.array([p[0] for p in x["tilt"]]); aa = np.array([p[1] for p in x["tilt"]])
        ax[1].plot(tt, aa, label="%s (최대 %.1f°, 평균 %.1f°)" % (x["name"], aa.max(), aa.mean()))
ax[1].set_xlabel("쥔 뒤 시간 [s] (바구니에 놓기 직전까지)"); ax[1].set_ylabel("캔 기울기 [°] (수직 기준)"); ax[1].grid(alpha=0.3); ax[1].legend(fontsize=9)
ax[1].set_title("② 운반 중 물품 기울기")
# ③
xs = np.arange(N); w = 0.38
dv = [x["det"] if x["det"] is not None else 0 for x in res]; gv = [x["grip"] if x["grip"] is not None else 0 for x in res]
b1 = ax[2].bar(xs - w / 2, dv, w, label="검출 오차 (잰 중심 - 실제)"); b2 = ax[2].bar(xs + w / 2, gv, w, label="잡는 점 오차 (손 - 계획)")
for bb, v, has in [(bb, v, x["det"] is not None) for bb, v, x in zip(b1, dv, res)] + [(bb, v, x["grip"] is not None) for bb, v, x in zip(b2, gv, res)]:
    ax[2].text(bb.get_x() + bb.get_width() / 2, v + 0.3, ("%.1f mm\n(%.0f%%)" % (v, 100 * v / (DIA * 1000))) if has else "잡지 못함", ha="center", fontsize=8)
ax[2].set_ylim(0, max(dv + gv + [1.0]) * 1.35)
ax[2].set_xticks(xs); ax[2].set_xticklabels([x["name"] for x in res]); ax[2].set_ylabel("mm"); ax[2].legend(fontsize=9); ax[2].grid(axis="y", alpha=0.3)
ax[2].set_title("③ 잡을 때 오차 (괄호: 캔 지름 64.4 mm 대비)")
fig.tight_layout(); fig.savefig(OUT + ".png", dpi=130)
md = ["| 자리 | 시도 | 잡기 | 운반 유지 | 바구니 | 기울기 최대/평균 ° | 검출 오차 mm | 잡는 점 오차 mm |", "|---|---|---|---|---|---|---|---|"]
for x in res:
    a_ = [p[1] for p in x["tilt"]]
    md.append("| %s | %d | %s | %s | %s | %s | %s | %s |" % (x["name"], x["tries"], "✔" if x["grasp"] else "✘", "✔" if x["carry"] else "✘", "✔" if x["inb"] else "✘",
              "%.1f / %.1f" % (max(a_), np.mean(a_)) if a_ else "-", "%.1f" % x["det"] if x["det"] is not None else "-", "%.1f" % x["grip"] if x["grip"] is not None else "-"))
open(OUT + ".md", "w").write("\n".join(md) + "\n"); print("\n".join(md)); print("png", OUT + ".png")
