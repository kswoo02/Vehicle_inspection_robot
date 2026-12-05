# [지표 task 2026-12-05] 통합 실행이 찾은 차(car, car2)와 문 앞 자세를 파일로 저장 -> sg_metric_rr.py 가 읽음 (다시 스캔 안 함)
import builtins, pickle, json
D = builtins.SG
rows = [dict(key=("B_" if r.get("spot", [0])[0] > 1.6 else "A_") + r.get("door", ""), spot=r.get("spot"), look_base=r.get("look_base"), approach=r.get("approach")) for i, r in enumerate(D["rows"])]
pickle.dump(dict(car=D.get("car"), car2=D.get("car2"), car_log=D.get("car_log"), car2_log=D.get("car2_log"), rows=rows),
            open(VINSP_TEST_DIR + "gn_data/integ_rr_car.pkl", "wb"))
print("@@ car saved", D.get("car") is not None, D.get("car2") is not None, json.dumps(rows))
