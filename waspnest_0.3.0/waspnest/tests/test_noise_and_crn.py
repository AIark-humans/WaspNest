"""Tests for configurable motion noise / pose drift, neighbor gating, localization metrics
and event-aligned common random numbers. Run: python tests/test_noise_and_crn.py"""
import json
import math
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import waspnest as wn

BIG = wn.World(2000, 2000)


def idle(agent_id, rng):
    return lambda obs: wn.Action()


def final_positions(scenario, factory=idle, seed=0, trials=1):
    """Final true (x, y) of the first agent per trial, via a metric on the last snapshot."""
    mx = lambda sc: (lambda prev, cur, final: cur.agents[0].x)
    my = lambda sc: (lambda prev, cur, final: cur.agents[0].y)
    res = wn.Experiment(scenario, {"p": factory}, seed, metrics={"x": mx, "y": my}).run(trials)
    return [(t.metrics["x"], t.metrics["y"]) for t in res.trials]


def scenario(noise=None, drift=None, profiles=(), **kw):
    base = dict(world=BIG, agents=(wn.AgentState("a", 1000, 1000),), steps=5,
                stop_on_all_found=False, motion_noise=noise, pose_drift=drift, profiles=profiles)
    base.update(kw)
    return wn.Scenario(**base)


# ---- actuation noise ---------------------------------------------------------
def test_default_motion_noise_is_neutral():
    mover = lambda i, rng: (lambda obs: wn.Action(speed=2.0, heading=0.7))
    assert final_positions(scenario(), mover) == final_positions(scenario(wn.MotionNoise()), mover)


def test_wind_and_speed_scale():
    assert final_positions(scenario(wn.MotionNoise(wind_mps=(1.0, -2.0)))) == [(1005.0, 990.0)]
    walker = lambda i, rng: (lambda obs: wn.Action(speed=4.0, heading=0.0))
    (x, y), = final_positions(scenario(wn.MotionNoise(speed_scale=0.5)), walker)
    assert math.isclose(x, 1000 + 5 * 2.0) and math.isclose(y, 1000)


def _spread(dt, steps, trials=400, **noise):
    xs = [x for x, _ in final_positions(scenario(wn.MotionNoise(**noise), dt=dt, steps=steps), trials=trials, seed=7)]
    return statistics.pstdev(xs)


def test_position_diffusion_independent_of_dt():
    coarse, fine = _spread(1.0, 16, position_diffusion_m_per_sqrt_s=1.0), \
                   _spread(0.25, 64, position_diffusion_m_per_sqrt_s=1.0)
    assert abs(coarse - 4.0) < 0.5 and abs(fine - 4.0) < 0.5, (coarse, fine)     # sqrt(16 s) = 4 m


def test_speed_noise_independent_of_dt():
    walker = lambda i, rng: (lambda obs: wn.Action(speed=5.0, heading=0.0))
    def spread(dt, steps):
        sc = scenario(wn.MotionNoise(speed_noise_per_sqrt_s=0.2), dt=dt, steps=steps)
        return statistics.pstdev(x for x, _ in final_positions(sc, walker, seed=3, trials=400))
    coarse, fine = spread(1.0, 16), spread(0.25, 64)
    assert abs(coarse - fine) < 0.15 * coarse, (coarse, fine)                     # ~ v*sigma*sqrt(T) = 4 m


def test_profile_overrides_scenario_noise():
    sc = scenario(wn.MotionNoise(wind_mps=(1, 0)),
                  agents=(wn.AgentState("a", 1000, 1000), wn.AgentState("b", 1000, 1000)),
                  profiles=(wn.AgentProfile("b", motion_noise=wn.MotionNoise(wind_mps=(0, 3))),))
    last = {}
    def watch(i, rng):
        return lambda obs: (last.__setitem__(i, obs.self_state), wn.Action())[1]
    wn.Experiment(sc, {"p": watch}).run(1)
    assert (last["a"].x, last["a"].y) == (1004.0, 1000.0) and (last["b"].x, last["b"].y) == (1000.0, 1012.0)


def test_motion_noise_identical_across_policies():
    quiet = lambda i, rng: (lambda obs: wn.Action(speed=1.0, heading=0.3))
    chatty = lambda i, rng: (lambda obs: wn.Action(speed=1.0, heading=0.3, scan=False, broadcast="hi"))
    sc = scenario(wn.MotionNoise(position_diffusion_m_per_sqrt_s=1.0, heading_diffusion_rad_per_sqrt_s=0.1,
                                 speed_noise_per_sqrt_s=0.1), steps=8)
    res = wn.Experiment(sc, {"quiet": quiet, "chatty": chatty}, 5,
                        metrics={"x": lambda s: (lambda p, c, f: c.agents[0].x)}).run(5)
    by = {(t.policy, t.index): t.metrics["x"] for t in res.trials}
    assert all(by["quiet", i] == by["chatty", i] for i in range(5))


# ---- pose drift & pose metric ---------------------------------------------------
def _drift(dt, steps, trials=400, **kw):
    sc = scenario(None, wn.PoseDrift(position_rw_m_per_sqrt_s=1.0), dt=dt, steps=steps, **kw)
    res = wn.Experiment(sc, {"p": idle}, 11, metrics={"e": wn.pose_error()}).run(trials)
    return statistics.mean(t.metrics["e"] for t in res.trials)


def test_pose_drift_grows_and_is_dt_invariant():
    coarse, fine = _drift(1.0, 16), _drift(0.25, 64)
    expected = 4.0 * math.sqrt(math.pi / 2)                       # mean of a 2-D Rayleigh, sigma=4 per axis
    assert abs(coarse - expected) < 0.5 and abs(fine - expected) < 0.5, (coarse, fine, expected)
    assert _drift(1.0, 4) < coarse                                 # error grows with time


def test_pose_error_zero_without_models_and_heading_component():
    res = wn.Experiment(scenario(), {"p": idle}, metrics={"e": wn.pose_error()}).run(1)
    assert res.trials[0].metrics["e"] == 0.0
    sc = scenario(None, wn.PoseDrift(heading_rw_rad_per_sqrt_s=0.2), steps=30)
    res = wn.Experiment(sc, {"p": idle}, metrics={"h": wn.pose_error(component="heading")}).run(1)
    assert res.trials[0].metrics["h"] > 0


def test_drift_does_not_move_the_true_agent():
    sc = scenario(None, wn.PoseDrift(position_rw_m_per_sqrt_s=5.0))
    assert final_positions(sc) == [(1000.0, 1000.0)]


# ---- neighbor field of view / line of sight -------------------------------------
def _views(world=None, **kw):
    seen = []
    def factory(agent_id, rng):
        return lambda obs: (seen.append(obs.neighbors) if agent_id == "a" else None, wn.Action())[1]
    sc = wn.Scenario(world or wn.World(100, 100),
                     (wn.AgentState("a", 10, 10, heading=0.0), wn.AgentState("b", 5, 10),
                      wn.AgentState("c", 20, 10)), neighbor_topology=wn.Complete(), steps=2, **kw)
    wn.Experiment(sc, {"p": factory}).run(1)
    return sorted(n.id for n in seen[0])


def test_neighbor_fov_hides_agents_behind():
    assert _views() == ["b", "c"]
    assert _views(neighbor_fov_rad=math.pi / 2) == ["c"]                  # b is directly behind a
    assert _views(neighbor_fov_rad=math.tau) == ["b", "c"]


def test_neighbor_line_of_sight_uses_obstacles():
    wall = wn.World(100, 100, (wn.RectangleObstacle(14, 5, 16, 15),))
    assert _views(wall) == ["b", "c"]                                    # off by default
    assert _views(wall, neighbor_line_of_sight=True) == ["b"]            # wall hides c


# ---- localization metric -------------------------------------------------------
def test_fix_error_statistics():
    def factory(agent_id, rng):
        return lambda obs: wn.Action(fix=wn.PositionFix(13.0, 10.0, obs.time_s))   # object sits at (12, 10)
    sc = wn.Scenario(wn.World(100, 100), (wn.AgentState("a", 50, 50),), (wn.RescueObject("o", 12, 10),),
                     steps=4, stop_on_all_found=False)
    res = wn.Experiment(sc, {"p": factory}, metrics={"m": wn.fix_error(), "x": wn.fix_error("max"),
                                                     "l": wn.fix_error("last")}).run(1)
    assert res.trials[0].metrics == {"m": 1.0, "x": 1.0, "l": 1.0}
    none = wn.Experiment(sc, {"p": idle}, metrics={"m": wn.fix_error()}).run(1)
    assert none.trials[0].metrics["m"] is None


def test_fix_error_tracks_moving_object_at_fix_time():
    def factory(agent_id, rng):                  # reports where the object is at the *fix* time
        return lambda obs: wn.Action(fix=wn.PositionFix(12.0 + 1.0 * obs.time_s, 10.0, obs.time_s))
    sc = wn.Scenario(wn.World(100, 100), (wn.AgentState("a", 50, 50),),
                     (wn.RescueObject("o", 12, 10, vx=1.0),), steps=6, stop_on_all_found=False)
    res = wn.Experiment(sc, {"p": factory}, metrics={"m": wn.fix_error("max")}).run(1)
    assert res.trials[0].metrics["m"] < 1e-9


# ---- event-aligned common random numbers ---------------------------------------
def test_object_detection_draw_ignores_other_objects():
    def detection_time(extra):
        objs = tuple(wn.RescueObject(f"x{i}", 11 + i, 10) for i in range(extra)) + (wn.RescueObject("o1", 12, 10),)
        sc = wn.Scenario(wn.World(100, 100), (wn.AgentState("a", 10, 10),), objs,
                         sensor=wn.DetectionSensor(50, 0.3, position_noise_m=0.5), steps=12,
                         stop_on_all_found=False)
        res = wn.Experiment(sc, {"p": idle}, 21).run(30)
        return [dict(t.detection_times).get("o1") for t in res.trials]
    base = detection_time(0)
    assert sum(v is not None for v in base) >= 20          # non-vacuous: most trials detect o1
    assert base == detection_time(3)


def test_link_loss_decision_depends_only_on_sender_recipient_and_step():
    def delivered_even(always):
        def factory(agent_id, rng):
            return lambda obs: wn.Action(broadcast="m" if always or int(obs.time_s) % 2 == 0 else None)
        sc = wn.Scenario(wn.World(100, 100), tuple(wn.AgentState(n, 10 + 5 * i, 10) for i, n in enumerate("abc")),
                         communication=wn.Network(wn.Complete(), loss=0.5), steps=30)
        sim = wn.Simulation(sc, factory, 4)
        out = set()
        while sim.termination is None:
            out.update(d for d in sim.step().delivered if d[2] % 2 == 0)
        return out
    only_even, every_step = delivered_even(False), delivered_even(True)
    assert only_even == every_step and 0 < len(only_even)


def test_neighbor_noise_keyed_by_pair_and_step():
    def noisy(extra_agent):
        seen = []
        def factory(agent_id, rng):
            return lambda obs: (seen.append({n.id: (n.x, n.y) for n in obs.neighbors}) if agent_id == "a" else None,
                                wn.Action())[1]
        agents = (wn.AgentState("a", 10, 10), wn.AgentState("b", 15, 10)) + \
                 ((wn.AgentState("z", 12, 12),) if extra_agent else ())
        sc = wn.Scenario(wn.World(100, 100), agents, neighbor_topology=wn.Complete(), steps=4,
                         neighbor_noise=wn.PoseNoise(1.0))
        wn.Experiment(sc, {"p": factory}, 8).run(1)
        return [s["b"] for s in seen]
    assert noisy(False) == noisy(True)                                    # b's noise ignores z's presence


# ---- configuration plumbing -----------------------------------------------------
def test_full_configuration_round_trips_and_validates():
    sc = wn.Scenario(wn.World(100, 100), (wn.AgentState("a", 1, 1), wn.AgentState("b", 5, 5)),
                     neighbor_topology=wn.Complete(), neighbor_fov_rad=2.0, neighbor_line_of_sight=True,
                     motion_noise=wn.MotionNoise(0.9, 0.1, 0.05, 0.3, (0.5, -0.5)),
                     pose_drift=wn.PoseDrift(0.2, 0.01),
                     profiles=(wn.AgentProfile("b", motion_noise=wn.MotionNoise(wind_mps=(1, 1)),
                                               pose_drift=wn.PoseDrift(1.0)),))
    assert wn.Scenario.from_dict(json.loads(json.dumps(sc.to_dict()))) == sc
    for bad in (lambda: wn.MotionNoise(speed_scale=-1), lambda: wn.MotionNoise(wind_mps=(1, 2, 3)),
                lambda: wn.PoseDrift(position_rw_m_per_sqrt_s=-0.1),
                lambda: wn.Scenario(wn.World(10, 10), (wn.AgentState("a", 1, 1),), neighbor_fov_rad=1.0),
                lambda: wn.Scenario(wn.World(10, 10), (wn.AgentState("a", 1, 1),), motion_noise="wind"),
                lambda: wn.fix_error("median"), lambda: wn.pose_error(component="z")):
        try:
            bad()
            raise AssertionError("expected a validation error")
        except (ValueError, TypeError):
            pass


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as exc:                                       # noqa: BLE001
                failed += 1; print("FAIL", name, "->", f"{type(exc).__name__}: {str(exc)[:110]}")
    sys.exit(1 if failed else 0)
