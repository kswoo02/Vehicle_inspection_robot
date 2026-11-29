"""시연 페이지 데이터: step4.log + 녹화 index.csv -> demo_page/data.json (최신 실행 1개)
실행: python3 make_demo_data.py <step4.log> <video_frames 폴더> <출력 data.json> [영상 배속]"""
import csv, json, os, re, sys

log_path, frames, out = sys.argv[1], sys.argv[2], sys.argv[3]
speed = float(sys.argv[4]) if len(sys.argv) > 4 else 2.0
L = open(log_path, encoding="utf-8", errors="replace").read().splitlines()
M = [l[len("[main] "):] for l in L if l.startswith("[main] ")]
ts = [m.group(1) for l in L for m in [re.match(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)Z", l)] if m]
fails = [l[len("[FAIL] "):] for l in L if l.startswith("[FAIL] ")]
result = next((l for l in reversed(L) if l.startswith("[RESULT]")), "[RESULT] (끝나지 않음)")
total = next((float(m.group(1)) for x in M for m in [re.search(r"총 시간 ([\d.]+) s", x)] if m), None)

spots = {s: dict(spot=s, status="검사 안 함", detail="") for s in ("P1", "P2", "P4", "P5")}
for x in M:
    m = re.match(r"\[집기 불가\] (P\d): (.*)", x)
    if m:
        spots[m.group(1)].update(status="집기 불가", detail=m.group(2))
    m = re.match(r"\[위험 물품\] (P\d) 시점(\d+) .*수평 오차 ([\d.]+) cm", x)
    if m:
        spots[m.group(1)].update(status="검출", view=int(m.group(2)), err_cm=float(m.group(3)))
    m = re.match(r"\[놓기 확인\] (P\d) \S+: \{'inside': (True|False), 'local_xy_cm': \(([-\d.]+), ([-\d.]+)\)", x)
    if m:
        spots[m.group(1)].update(status="바구니 안" if m.group(2) == "True" else "바구니 밖",
                                 basket_cm=round((float(m.group(3)) ** 2 + float(m.group(4)) ** 2) ** 0.5, 1))
    m = re.match(r"\[집기 보류\(각도\)\] (P\d) .*손목 yaw ([-+\d.]+) rad", x)
    if m:
        spots[m.group(1)].update(status="집기 보류(각도)", detail="필요한 손목 yaw " + m.group(2) + " rad > 0.05")
    m = re.match(r"\[위험 물품 처리 완료\] (P\d) .*최대 미끄러짐 ([\d.]+) cm", x)
    if m:
        spots[m.group(1)].update(status="처리 완료", slip_cm=float(m.group(2)))
    m = re.match(r"\s+(P\d) 검사 완료", x)
for x in M:
    m = re.match(r"\s*(P\d) 검사 완료 \(t=([\d.]+) s\)", x.strip() and x)
    if m and spots[m.group(1)]["status"] == "검사 안 함":
        spots[m.group(1)].update(status="검사 완료 (생수 없음)")
for f in fails:
    m = re.match(r"(P\d)", f)
    if m and spots[m.group(1)]["status"] not in ("처리 완료",):
        spots[m.group(1)].update(status="실패", detail=f)

travel = []
cur = None
for x in M:
    m = re.search(r"\[문 각도\] (.+?) 출발", x)
    if m:
        cur = m.group(1)
    m = re.match(r"\[베이스\] 경로 ([\d.]+) m, 경유점 \d+ 개, 예상 ([\d.]+) s \(모퉁이 감속 전 ([\d.]+) s", x)
    if m:
        travel.append(dict(leg=cur or "놓기 직선", m=float(m.group(1)), t=float(m.group(2)), t0=float(m.group(3))))
        cur = None

def cat(stage):
    for k, c in (("회전", "turn"), ("이동", "move"), ("진입", "move"), ("빠져나옴", "move"), ("도착", "move"),
                 ("놓기", "place"), ("바구니", "place"), ("집기", "grasp"), ("손가락", "grasp"), ("물품", "grasp"),
                 ("시점", "scan"), ("리프트", "scan"), ("손목", "scan"), ("팔", "scan")):
        if k in stage:
            return c
    return "other"

rows = list(csv.DictReader(open(os.path.join(frames, "index.csv")))) if os.path.exists(os.path.join(frames, "index.csv")) else []
segs = []
for r in rows:
    t, st = float(r["t"]), r["stage"] or "준비"
    if segs and segs[-1][2] == st:
        segs[-1][1] = t
    else:
        segs.append([t, t, st])
t0 = float(rows[0]["t"]) if rows else 0.0
timeline = [dict(a=round(a - t0, 2), b=round(b - t0, 2), stage=s, cat=cat(s)) for a, b, s in segs]
events = []
for x in M:
    for key, kind in (("[임무] 위험 물품 감지", "detect"), ("[놓기 확인]", "place"), ("[잘림(화면 가장자리)]", "cut"), ("[위험 물품 처리 완료]", "done")):
        if x.startswith(key):
            events.append(dict(kind=kind, text=x))
pj = os.path.join(os.path.dirname(os.path.abspath(out)), "parts.json")
video = json.load(open(pj)) if os.path.exists(pj) else dict(parts=[], speed=speed)
hist = []
ht = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(out))), "output", "videos", "index.tsv")
if os.path.exists(ht):
    for line in open(ht, encoding="utf-8"):
        f = line.rstrip("\n").split("\t")
        if len(f) >= 3:
            hist.append(dict(stamp=f[0], name=f[1], result=f[2].replace("[RESULT] ", "")))
hist = hist[::-1][:30]
run_name = os.environ.get("RUN_NAME", "")
changes = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "demo_changes.json"), encoding="utf-8"))
data = dict(started=(ts[0].replace("T", " ") + " UTC") if ts else None, result=result.replace("[RESULT] ", ""), ok="통과" in result,
            fails=fails, sim_total_s=total, video=video, history=hist, run_name=run_name,
            spots=list(spots.values()), travel=travel, timeline=timeline, events=events, changes=changes)
json.dump(data, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
print("DATA", out, len(timeline), "segments", len(travel), "legs", data["result"])
