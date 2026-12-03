"""Check close-follow motion, route pacing and the Stretch stop interlock."""

import ast
import asyncio
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pc1_simulation.control.lynx_controller import CLOSE_DEPTH, FOLLOW_DEPTH, LynxController, Scan


LO, HI = np.array([-.3, -.27]), np.array([.3, .27])


def scan_message(no_return=-1.0):
    count = 3200
    return SimpleNamespace(ranges=np.full(count, no_return), angle_min=-math.pi,
                           angle_increment=2 * math.pi / count, range_min=.05, range_max=20.)


def test_close_follow_moves_inside_normal_gap_and_reports_loss():
    controller = LynxController(LO, HI, .1, lambda: np.zeros(4), lambda: True, lambda: 1.0)
    controller.scan = 1., Scan.from_message(scan_message(), np.eye(4), isaac=True)
    controller.see(1., 1.36, 0., .9)
    assert controller.command("follow", 1.) == "done"
    assert controller.step(1.) == (0., 0.)
    assert controller.command("follow_close", 1.) == "done"
    assert controller.close_follow_depth(1.) is None
    controller.see(1., 1.25, 0., .9)
    assert controller.step(1.)[0] > 0.
    assert controller.close_follow_depth(1.) == 1.25
    obstacle = scan_message()
    obstacle.ranges[1600] = .36
    controller.scan = 1.1, Scan.from_message(obstacle, np.eye(4), isaac=True)
    assert controller.step(1.1) == (0., 0.)
    assert controller.close_follow_depth(1.1) is None
    controller.see(1.2, 0., 0., 0.)
    assert controller.step(1.2) == (0., 0.)
    assert controller.close_follow_depth(1.2) is None


def test_both_follow_modes_reverse_straight_until_spacing_recovers():
    for mode, goal in (("follow", FOLLOW_DEPTH), ("follow_close", CLOSE_DEPTH)):
        controller = LynxController(LO, HI, .1, lambda: np.zeros(4), lambda: True, lambda: 1.0)
        controller.scan = 1., Scan.from_message(scan_message(), np.eye(4), isaac=True)
        assert controller.command(mode, 1.) == "done"

        controller.see(1., goal - .12, 0., .9)
        assert controller.step(1.) == (0., 0.)
        controller.see(1.1, goal - .22, .2, .9)
        speed, turn = controller.step(1.1)
        assert -.12 <= speed < 0. and turn == 0.
        assert controller.why == "backing_away"
        assert controller.close_follow_depth(1.1) is None

        controller.see(1.2, goal - .12, 0., .9)
        assert controller.step(1.2)[0] < 0.
        controller.see(1.3, goal - .07, 0., .9)
        assert controller.step(1.3) == (0., 0.)
        controller.see(1.4, goal + .1, 0., .9)
        assert controller.step(1.4)[0] > 0.


def test_follow_backoff_checks_rear_scan_and_observation_freshness():
    controller = LynxController(LO, HI, .1, lambda: np.zeros(4), lambda: True, lambda: 1.0)
    assert controller.command("follow_close", 1.) == "done"
    controller.see(1., .8, 0., .9)
    rear_obstacle = scan_message()
    rear_obstacle.ranges[0] = .36
    controller.scan = 1., Scan.from_message(rear_obstacle, np.eye(4), isaac=True)
    assert controller.step(1.) == (0., 0.)
    assert controller.why == "obstacle_or_unknown"
    assert controller.close_follow_depth(1.) is None

    assert controller.step(1.9) == (0., 0.)
    assert controller.why == "target_unavailable"
    controller.see(1.9, .8, 0., .9)
    assert controller.step(1.9) == (0., 0.)
    assert controller.why == "scan_unavailable"

    controller.scan = 1.9, Scan.from_message(scan_message(), np.eye(4), isaac=True)
    assert controller.step(1.9, work=True) == (0., 0.)
    assert controller.step(1.9)[0] < 0.
    assert controller.command("wait", 1.9) == "done"
    assert controller.step(1.9) == (0., 0.)
    assert controller.command("call", 1.9) == "done"
    controller.see(1.9, .3, 0., .9)
    assert controller.step(1.9) == (0., 0.)


def test_stretch_interlock_brakes_and_times_out_until_lynx_is_ready():
    source = Path(__file__).resolve().parents[2] / "control/auto_sim.py"
    tree = ast.parse(source.read_text())
    functions = [node for node in tree.body if getattr(node, "name", None) == "_auto_step"]
    drive = dict(status="run", v=.12)
    state = dict(t=1., mode="wheel", drive=drive, close_follow_guard=True)
    writes = []
    ready = False
    scope = dict(AUTO=state, T_={}, close_follow_motion_ready=lambda: ready,
                 base_pose2d=lambda: (0., 0., 0.), refresh_lynx_observation=lambda: None,
                 holo_drive=lambda *args, **kwargs: writes.append(("brake", args[:3])),
                 _drive_step=lambda dt: writes.append("move"),
                 _lynx_step=lambda dt: None, _record=lambda *args: None, math=math)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), scope)
    step = scope["_auto_step"]
    step(.1)
    assert writes == [("brake", (0., 0., 0.))] and drive["v"] == 0.
    ready = True
    step(.1)
    assert writes[-1] == "move" and "close_follow_paused_at" not in state
    ready = False
    step(.1)
    step(13.)
    assert writes[-1] == ("brake", (0., 0., 0.)) and drive["status"] == "lynx_wait_timeout"


def test_around_path_waits_for_lynx_before_each_half_meter():
    from pc1_simulation.navigation.auto_core import lookahead_point

    source = Path(__file__).resolve().parents[2] / "navigation/auto_mission.py"
    tree = ast.parse(source.read_text())
    functions = [node for node in tree.body if getattr(node, "name", None) == "nav_close_follow"]
    position = [0., 0., 0.]
    events = []

    async def wait(tag):
        events.append(("ready", tag))

    async def nav(goal, yaw, **options):
        events.append(("move", round(goal[0] - position[0], 2), options["vmax"]))
        position[:] = [*goal, yaw]
        return True

    scope = dict(AUTO={"close_follow_guard": True, "grid": object(), "kin": {"r_base": .22}},
                 PRM={"nav_margin": .07}, base_pose2d=lambda: tuple(position),
                 wait_for_close_follow=wait, nav=nav, lynx_discs=lambda margin: [],
                 plan_path=lambda grid, start, goal, *args, **kw: [start, goal],
                 lookahead_point=lookahead_point, np=np)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), scope)
    assert asyncio.run(scope["nav_close_follow"](np.array([1.2, 0.]), .6, "around"))
    assert events == [("ready", "around_0"), ("move", .50, .12),
                      ("ready", "around_1"), ("move", .50, .12),
                      ("ready", "around_2"), ("move", .20, .12)]
    assert position[2] == .6
