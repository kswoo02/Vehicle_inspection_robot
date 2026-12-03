# [수정 2026-12-02 사용자] 미션 단계·주요 로그를 터미널에 출력 (끝나면 종료):  python3 -I stage_watch.py <이 폴더>
import json, sys, time
sys.path.insert(0, sys.argv[1]); from q import q
KEYS = ("[시험]", "back_off", "건너뜀", "복귀", "escape", "nav blocked", "searching", "handover", "basket place", "no path", "lynx yields", "yield", "car width", "반대편", "timeout", "중단", "실패", "error", "Error", "done", "result", "lynx close follow")
seen_t, last_state = -1.0, None
while True:
    try:
        out = q('import builtins,json;A=builtins.AUTO_NS["AUTO"];N=builtins.AUTO_NS;print(json.dumps(dict(s=A.get("state"),t=A.get("t"),p=[round(v,2) for v in N["base_pose2d"]()],l=[round(v,2) for v in N["lynx_pose"]()],log=[e for e in A["log"] if e["t"]>%f][-20:],err=A.get("error"),res=A.get("result")),ensure_ascii=False,default=str))' % seen_t)
        d = json.loads(out.strip().splitlines()[-1])
    except Exception as e:
        print("조회 실패", e, flush=True); time.sleep(5); continue
    for e in d["log"]:
        seen_t = max(seen_t, e["t"])
        m = e.get("msg", "")
        if any(k in m for k in KEYS) or (m == "path" and str(e.get("tag","")).startswith("around") and e.get("tag","").endswith("_0")):
            print("t=%.0f %s %s" % (e["t"], m, json.dumps({k: v for k, v in e.items() if k not in ("t", "msg", "state")}, ensure_ascii=False)[:160]), flush=True)
    if d["s"] != last_state:
        print("== t=%.0f 단계 %s | Stretch %s Lynx %s" % (d["t"] or 0, d["s"], d["p"][:2], d["l"][:2]), flush=True)
        last_state = d["s"]
    if d["err"] or d["s"] in ("done", "error", "aborted"):
        print("끝: state=%s error=%s result=%s" % (d["s"], d["err"], str(d["res"])[:200]), flush=True); break
    time.sleep(4)
