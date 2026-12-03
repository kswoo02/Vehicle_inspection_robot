"""[sim2real 2026-12-03] Isaac 안에서 실행: 위치 추정 붙이기. 모드는 환경변수 대신 아래 LOC_MODE_REQ (kit_inject 가 앞에 넣음)."""
import builtins
NS = builtins.AUTO_NS
exec(open(NS["SIM"] + "localization/runtime.py").read(), NS)
print("[loc]", NS["loc_install"](globals().get("LOC_MODE_REQ", "shadow"), corr=globals().get("LOC_CORR_REQ", "1") != "0"))
