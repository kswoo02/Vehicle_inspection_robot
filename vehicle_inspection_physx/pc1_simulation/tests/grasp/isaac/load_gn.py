import builtins
ns = builtins.AUTO_NS
builtins.GN_DOOR = "bench"; builtins.GN_ONLY = None; builtins.GN_LIDAR_GRID = False; builtins.GN_LOOK_POSE = (-0.54, -12.5, 0.0); builtins.GN_CASES = []; builtins.GN_TAG = "_none"
builtins.GN = {'done': False, 'phase': 'init', 'i': 0, 'n': 0, 'rows': [], 'err': None}
exec(open(VINSP_TEST_DIR + "tg_gn_body.py", encoding="utf-8").read(), ns)
print("@@", all(k in ns for k in ("place", "truth", "can_away", "lidar_fresh", "lidar_scan")))
