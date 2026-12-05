import builtins, json
W = builtins.BASE_W
json.dump(dict(cols=["t", "state", "x", "y", "z", "tilt_deg", "can_xyz_tilt", "finger_l", "lift", "held", "hand_xyz", "can_axis"], s=W["s"], err=W.get("err")),
          open(VINSP_LOG_DIR + "20261205_base_watch.json", "w"), ensure_ascii=False)
print("@@ dumped", len(W["s"]), W.get("err"))
