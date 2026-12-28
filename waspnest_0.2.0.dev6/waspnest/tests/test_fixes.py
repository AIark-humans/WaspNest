"""Regression tests for the reproducibility / validity fixes. Run: python tests/test_fixes.py
(or with pytest). Requires NumPy and SciPy for a few cases."""
import functools
import json
import math
import sys
import tempfile
from pathlib import Path
from random import Random

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import waspnest as wn


def world_scenario(**kw):
    base = dict(world=wn.World(100, 100), agents=(wn.AgentState("a", 10, 10),),
                objects=(wn.RescueObject("o1", 12, 10),), sensor=wn.IdealSensor(10), steps=5)
    base.update(kw)
    return wn.Scenario(**base)


def idle(agent_id, rng):
    return lambda obs: wn.Action()


# ---- numeric leniency -------------------------------------------------------
def test_numpy_scalars_accepted_and_exportable():
    net = wn.Network(wn.Complete(), delay_steps=np.int64(1), loss=np.float32(0.25),
                     radius_m=np.float32(5))
    assert type(net.delay_steps) is int and type(net.loss) is float and type(net.radius_m) is float
    exp = wn.Experiment(world_scenario(), {"idle": idle}, seed=np.int64(7),
                        policy_parameters={"idle": {"x": np.float32(0.5)}})
    res = exp.run(np.int64(2))
    with tempfile.TemporaryDirectory() as d:
        res.export(Path(d) / "out")


def test_numpy_metric_value_accepted():
    metric = lambda scenario: (lambda prev, cur, final: np.float64(cur.step))
    res = wn.Experiment(world_scenario(stop_on_all_found=False), {"idle": idle}, metrics={"m": metric}).run(1)
    assert res.trials[0].metrics["m"] == 5.0


# ---- detection probability independent of dt -------------------------------
def test_scan_probability_hazard_math():
    p = wn.scan_probability(0.3, 1.0, 0.5)
    assert math.isclose((1 - p) ** 2, 0.7)
    assert wn.scan_probability(0.3, None, 0.5) == 0.3
    assert wn.scan_probability(0.3, 1.0, 1.0) == 0.3
    assert wn.scan_probability(1.0, 1.0, 0.25) == 1.0 and wn.scan_probability(0.0, 1.0, 0.25) == 0.0


def _success_rate(dt, steps, calibrated, trials=1500):
    sensor = wn.DetectionSensor(radius_m=50, probability=0.3,
                                calibration_dt_s=1.0 if calibrated else None)
    scen = world_scenario(sensor=sensor, dt=dt, steps=steps)
    res = wn.Experiment(scen, {"idle": idle}, seed=3).run(trials)
    return wn.summarize(res)["idle"]["success_rate"]


def test_detection_rate_invariant_to_timestep_when_calibrated():
    coarse, fine = _success_rate(1.0, 2, True), _success_rate(0.5, 4, True)
    assert abs(coarse - fine) < 0.05, (coarse, fine)        # both ~ 1 - 0.7**2 = 0.51
    assert abs(coarse - 0.51) < 0.05
    uncal = _success_rate(0.5, 4, False)
    assert uncal > 0.70                                      # uncalibrated: 1 - 0.7**4 = 0.76


def test_bearing_camera_calibration_round_trips():
    cam = wn.BearingCamera(100, math.tau, probability=0.4, calibration_dt_s=0.5)
    scen = world_scenario(sensor=cam)
    again = wn.Scenario.from_dict(json.loads(json.dumps(scen.to_dict())))
    assert again.sensor == cam and again == scen


# ---- clutter stream independent of true hits -------------------------------
def test_clutter_independent_of_true_hit_count():
    cam = wn.BearingCamera(range_m=100, fov_rad=math.tau, false_alarm_rate_hz=3.0)
    agent = wn.AgentState("a", 0, 0, 0)

    def clutter(n_objects):
        objs = tuple(wn.RescueObject(f"o{i}", 10 + i, 5) for i in range(n_objects))
        rng, crng, out = Random(1), Random(2), []
        for k in range(20):
            hits = cam.observe_bearings(agent, objs, float(k), 1.0, rng, crng)
            out.append(sorted(h.measurement.angle_rad for h in hits if h.object_id is None))
        return out

    assert clutter(0) == clutter(5)


def test_bearings_not_in_object_id_order():
    cam = wn.BearingCamera(range_m=100, fov_rad=math.tau)
    objs = tuple(wn.RescueObject(f"o{i}", 10 + i, 5 - i) for i in range(8))
    agent = wn.AgentState("a", 0, 0, 0)
    orders = {tuple(h.object_id for h in cam.observe_bearings(agent, objs, 0.0, 1.0, Random(s), Random(s)))
              for s in range(30)}
    assert len(orders) > 1                                   # shuffled, so order carries no identity


# ---- completion time and per-object times ----------------------------------
def test_completion_time_survives_stop_on_all_found_false():
    res = wn.Experiment(world_scenario(stop_on_all_found=False), {"idle": idle}).run(1)
    t = res.trials[0]
    assert t.elapsed_s == 5.0 and t.first_success_s == 1.0
    assert t.detection_times == (("o1", 1.0),)
    s = wn.summarize(res)["idle"]
    assert s["mean_first_success_s_when_observed"] == 1.0 and s["errors"] == 0


def test_kaplan_meier_censors_failures():
    far = lambda rng: world_scenario(objects=(wn.RescueObject("o1", 12 if rng.random() < .5 else 90, 10),))
    res = wn.Experiment(far, {"idle": idle}, seed=5).run(40)
    curve = wn.kaplan_meier(res, "idle")
    succ = sum(t.success for t in res.trials)
    assert 0 < succ < 40 and math.isclose(curve[-1][1], succ / 40)   # no censoring before events here
    assert all(b[1] >= a[1] for a, b in zip(curve, curve[1:]))


def test_mcnemar_exact_known_value():
    def make(a_ok, b_ok):
        return [wn.Trial("A", i, i, "h", a, 1.0, None, (), 0.0, (), 0, 0, 0) for i, a in enumerate(a_ok)] + \
               [wn.Trial("B", i, i, "h", b, 1.0, None, (), 0.0, (), 0, 0, 0) for i, b in enumerate(b_ok)]
    res = wn.Results({"policies": {}}, tuple(make([True]*5 + [False]*3, [False]*5 + [False]*3)))
    out = wn.mcnemar_exact(res, "A", "B")
    assert (out["only_a"], out["only_b"]) == (5, 0) and math.isclose(out["p_value"], 2 / 32)


# ---- failure handling, round trip, provenance ------------------------------
def test_on_error_record_keeps_run_alive():
    def failing_policy(agent_id, rng):
        def fail(observation):
            raise ValueError("intentional policy failure")
        return fail

    exp = wn.Experiment(world_scenario(), {"fail": failing_policy, "idle": idle})
    try:
        exp.run(1)
        raise AssertionError("expected the default to raise")
    except ValueError:
        pass
    res = exp.run(2, on_error="record")
    failed = [t for t in res.trials if t.policy == "fail"]
    assert [t.termination for t in failed] == ["error:ValueError"] * 2
    assert not any(t.success for t in failed) and len(res.manifest["errors"]) == 2
    assert all(t.success for t in res.trials if t.policy == "idle")
    assert wn.summarize(res)["fail"]["errors"] == 2


def test_export_load_round_trip_with_replay_and_metrics():
    metric = lambda scenario: (lambda prev, cur, final: float(cur.step))
    scen = world_scenario(sensor=wn.BearingCamera(100, math.tau, false_alarm_rate_hz=1.0), stop_on_all_found=False)
    res = wn.Experiment(scen, {"idle": idle}, seed=2, metrics={"steps": metric}).run(3, replay=True)
    with tempfile.TemporaryDirectory() as d:
        res.export(Path(d) / "r")
        back = wn.Results.load(Path(d) / "r")
    assert back.trials == res.trials and back.manifest == json.loads(json.dumps(res.manifest))
    assert back.replays == res.replays


def test_manifest_provenance_fields():
    policy = functools.partial(lambda i, rng, gain: (lambda obs: wn.Action()), gain=2.5)
    res = wn.Experiment(world_scenario(), {"p": policy}).run(1)
    assert "gain=2.5" in res.manifest["policies"]["p"]["factory"]
    assert "dependencies" in res.manifest and set(res.manifest["callback_sources"]) >= {"policies", "mission"}


def test_runs_are_reproducible():
    scen = world_scenario(sensor=wn.DetectionSensor(30, 0.5, position_noise_m=1.0), steps=10, stop_on_all_found=False)
    a = wn.Experiment(scen, {"idle": idle}, seed=9).run(5, replay=True)
    b = wn.Experiment(scen, {"idle": idle}, seed=9).run(5, replay=True)
    assert a.trials == b.trials
    assert a.replays == b.replays


# ---- neighbor observation model ---------------------------------------------
def _neighbor_views(**kw):
    seen = []
    def factory(agent_id, rng):
        def policy(obs):
            if agent_id == "a":
                seen.append(obs.neighbors)
            return wn.Action()
        return policy
    scen = wn.Scenario(wn.World(100, 100), (wn.AgentState("a", 10, 10), wn.AgentState("b", 15, 10)),
                       neighbor_topology=wn.Complete(), steps=4, **kw)
    wn.Experiment(scen, {"p": factory}, seed=4).run(1)
    return seen


def test_neighbor_radius_and_noise():
    assert all(len(n) == 1 and n[0].x == 15 for n in _neighbor_views())          # unchanged default
    assert all(n == () for n in _neighbor_views(neighbor_radius_m=3.0))           # out of range
    noisy = _neighbor_views(neighbor_radius_m=10.0, neighbor_noise=wn.PoseNoise(position_std_m=1.0))
    assert all(len(n) == 1 and n[0].x != 15 for n in noisy)
    assert noisy == _neighbor_views(neighbor_radius_m=10.0, neighbor_noise=wn.PoseNoise(position_std_m=1.0))
    try:
        world_scenario(neighbor_radius_m=3.0)
        raise AssertionError("expected ValueError without a topology")
    except ValueError:
        pass


def test_scenario_round_trip_with_neighbor_model():
    scen = wn.Scenario(wn.World(100, 100), (wn.AgentState("a", 1, 1), wn.AgentState("b", 5, 5)),
                       neighbor_topology=wn.KNearest(1), neighbor_radius_m=20.0,
                       neighbor_noise=wn.PoseNoise(1.0, 0.1))
    assert wn.Scenario.from_dict(json.loads(json.dumps(scen.to_dict()))) == scen


def test_plot_has_interval_whiskers():
    res = wn.Experiment(world_scenario(), {"idle": idle}).run(4)
    with tempfile.TemporaryDirectory() as d:
        svg = wn.plot_success(res, Path(d) / "s.svg").read_text()
    assert "<path" in svg and "stroke-width" in svg


if __name__ == "__main__":
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn(); print("PASS", name)
            except Exception as exc:                                   # noqa: BLE001
                failed += 1; print("FAIL", name, "->", f"{type(exc).__name__}: {str(exc)[:90]}")
    sys.exit(1 if failed else 0)
