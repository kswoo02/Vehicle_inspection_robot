import omni.usd, asyncio, builtins
st = omni.usd.get_context().get_stage()
paths = [str(p.GetPath()) for p in st.Traverse() if p.GetName() in ("interior__seat_driver_cushion", "interior__seat_passenger_cushion", "interior__rear_cushion")]
async def _r():
    for s in paths:
        st.GetPrimAtPath(s).SetActive(False)
    await builtins.AUTO_NS["sim_sleep"](0.2)
    for s in paths:
        st.GetPrimAtPath(s).SetActive(True)
    builtins.RECOOK = "done"
builtins.RECOOK = None
asyncio.ensure_future(_r()); print("@@", paths)
