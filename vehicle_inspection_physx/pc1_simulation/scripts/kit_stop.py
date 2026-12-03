"""Isaac 안에서 실행: 시나리오 멈추고 녹화 발행 끄고 일시정지.
호스트:  python3 /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/external/Vehicle_inspection_robot/inspection_ui/tools/isaac_inject.py /home/rokey/vehicle_inspection_lynx_sim2real/vehicle_inspection_physx/pc1_simulation/scripts/kit_stop.py
"""
import builtins

import omni.timeline

_ns = builtins.__dict__.get("AUTO_NS") or {}
_t = _ns.get("AUTO_TASK")
if _t is not None and not _t.done():
    _t.cancel()
if "AUTO" in _ns:
    _ns["AUTO"]["drive"] = None
if "rec_stop" in _ns:
    _ns["rec_stop"]()
omni.timeline.get_timeline_interface().pause()
print("[kit] 멈춤")
