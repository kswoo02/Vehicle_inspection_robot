
import time
import math
import omni.graph.core as og

NAMES = [
    "fl_wheel_joint",
    "fr_wheel_joint",
    "rl_wheel_joint",
    "rr_wheel_joint"
]

TIMEOUT = 0.5


def setup(db):
    state = db.per_instance_state
    state.last_stamp = None
    state.last_rx = None
    state.active = False


def compute(db):

    state = db.per_instance_state
    now = time.monotonic()

    stamp = float(db.inputs.stamp)

    names = list(db.inputs.names)
    velocities = list(db.inputs.velocities)

    valid = (
        len(names) == 4
        and len(velocities) == 4
        and set(names) == set(NAMES)
        and all(
            math.isfinite(v)
            for v in velocities
        )
    )

    if valid and math.isfinite(stamp) and stamp > 0:

        if stamp != state.last_stamp:
            state.last_stamp = stamp
            state.last_rx = now

    fresh = (
        state.last_rx is not None
        and now - state.last_rx <= TIMEOUT
    )

    active = fresh and valid

    if active:

        commands = dict(
            zip(names, velocities)
        )

        output = [
            max(-3.0, min(3.0, commands[n]))
            for n in NAMES
        ]

    else:
        output = [0.0, 0.0, 0.0, 0.0]

    if active != state.active:

        if active:
            print("[LYNX WATCHDOG] ACTIVE")

        else:
            print("[LYNX WATCHDOG] STOP")

        state.active = active

    db.outputs.safeNames = NAMES
    db.outputs.safeVelocity = output

    db.outputs.execOut = (
        og.ExecutionAttributeState.ENABLED
    )

    return True
