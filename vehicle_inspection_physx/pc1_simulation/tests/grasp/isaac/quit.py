import builtins, omni.kit.app
t = getattr(builtins, "TG_TASK", None)
if t is not None and not t.done(): t.cancel()
omni.kit.app.get_app().post_uncancellable_quit(0)
print("quit requested")
