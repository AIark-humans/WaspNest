"""Seed-level parallelism, including true Windows-compatible process spawning."""

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

import waspnest as wn


def make_scenario(rng):
    field = wn.ScalarField("temperature", width=20, height=20, resolution=1,
                           initial_value=rng.random())
    return wn.Scenario(wn.World(20, 20),
                       (wn.AgentState("a", rng.uniform(2, 5), 4), wn.AgentState("b", 7, 7)),
                       (wn.RescueObject("obj", 9, 9),),
                       sensor=wn.DetectionSensor(20, 0.3, position_noise_m=0.1),
                       communication=wn.Network(wn.Complete(), loss=0.4),
                       neighbor_topology=wn.Complete(), pose_noise=wn.PoseNoise(0.2),
                       fields=(field,), steps=12, stop_on_all_found=False)


def random_walk(agent_id, rng):
    def policy(observation):
        return wn.Action(speed=rng.random(), heading=rng.uniform(-1, 1),
                         scan=rng.random() > 0.5, broadcast="hello")
    return policy


def idle(agent_id, rng):
    return lambda observation: wn.Action(scan=False)


def fail(agent_id, rng):
    def policy(observation):
        if observation.step == 2:
            raise ValueError("intentional trial failure")
        return wn.Action()
    return policy


def invalid_scenario(rng):
    return None


def mutate_field(scenario):
    """Exercise scenario copying, not recommended metric behavior."""
    initial = scenario.fields[0].get(0, 0)
    scenario.fields[0].fill(99)
    return lambda previous, current, final: initial


def slow_pid(scenario):
    def observe(previous, current, final):
        time.sleep(0.12)
        return os.getpid()
    return observe


class MaximumField(wn.ScalarField):
    def superimpose(self, other):
        return self._combine(other, max)


def follow_field(agent_id, rng):
    return lambda observation: wn.Action(speed=observation.field_value)


class ParallelTests(unittest.TestCase):
    def setUp(self):
        self.experiment = wn.Experiment(make_scenario, {"b": random_walk, "a": random_walk},
                                       seed=113, metrics={"pose": wn.pose_error("time_mean")})

    def assert_same(self, expected, actual):
        self.assertEqual(expected.trials, actual.trials)
        self.assertEqual(expected.replays, actual.replays)
        self.assertEqual({k: v for k, v in expected.manifest.items() if k != "execution"},
                         {k: v for k, v in actual.manifest.items() if k != "execution"})

    def test_serial_process_and_thread_exact_equivalence(self):
        serial = self.experiment.run(7, replay=True)
        self.assertEqual(serial.manifest["execution"], {"backend": "serial", "workers": 1})
        for backend in ("thread", "process", "auto"):
            with self.subTest(backend=backend):
                result = self.experiment.run(7, replay=True, workers=3, backend=backend)
                self.assert_same(serial, result)
                self.assertEqual(result.manifest["execution"],
                                 {"backend": "process" if backend == "auto" else backend, "workers": 3})
                self.assertEqual([r.index for r in result.trials], [n for n in range(7) for _ in range(2)])
                for first, second in zip(result.trials[::2], result.trials[1::2]):
                    self.assertEqual(first.seed, second.seed)
                    self.assertEqual(first.metrics, second.metrics)
        self.assertEqual(len({row.seed for row in serial.trials}), 7)
        self.assertNotEqual(serial.replays[0].snapshots, serial.replays[2].snapshots)

    def test_process_workers_are_distinct_processes(self):
        scene = wn.Scenario(wn.World(5, 5), (wn.AgentState("a", 1, 1),), steps=1)
        result = wn.Experiment(scene, {"idle": idle}, metrics={"pid": slow_pid}).run(
            12, workers=2, backend="process")
        pids = {row.metrics["pid"] for row in result.trials}
        self.assertEqual(len(pids), 2)
        self.assertNotIn(os.getpid(), pids)

    def test_threads_actually_overlap_and_accept_local_factories(self):
        barrier = threading.Barrier(2, timeout=5)

        def scenario(rng):
            barrier.wait()
            return make_scenario(rng)

        result = wn.Experiment(scenario, {"idle": idle}).run(4, workers=2, backend="thread")
        self.assertEqual(len(result.trials), 4)

    def test_mutable_fields_are_private_per_parallel_policy(self):
        field = wn.ScalarField("mutable", width=5, height=5, resolution=1, initial_value=4)
        scene = wn.Scenario(wn.World(5, 5), (wn.AgentState("a", 1, 1),), fields=(field,), steps=1)
        exp = wn.Experiment(scene, {"a": idle, "b": idle}, metrics={"initial": mutate_field})
        for backend in ("thread", "process"):
            result = exp.run(6, workers=2, backend=backend)
            self.assertEqual([row.metrics["initial"] for row in result.trials], [4] * 12)
            self.assertEqual(field.get(0, 0), 4)

    def test_custom_field_superposition_survives_parallel_execution(self):
        first = wn.ScalarField("first", width=12, height=12, resolution=1, initial_value=2)
        second = MaximumField("second", width=12, height=12, resolution=1, initial_value=5)
        scene = wn.Scenario(wn.World(12, 12), (wn.AgentState("a", 1, 1),),
                            fields=(first, second), steps=1)
        experiment = wn.Experiment(scene, {"field": follow_field})
        with self.assertLogs("waspnest.simulation", "WARNING"):
            serial = experiment.run(2, replay=True)
            threaded = experiment.run(2, replay=True, workers=2, backend="thread")
        processed = experiment.run(2, replay=True, workers=2, backend="process")
        self.assertEqual(serial.replays[0].snapshots[-1].agents[0].x, 6)
        self.assert_same(serial, threaded)
        self.assert_same(serial, processed)

    def test_recorded_errors_replay_and_export_match(self):
        experiment = wn.Experiment(make_scenario, {"ok": idle, "fail": fail})
        serial = experiment.run(4, replay=True, on_error="record")
        for backend in ("thread", "process"):
            parallel = experiment.run(4, replay=True, on_error="record", workers=2, backend=backend)
            self.assert_same(serial, parallel)
            self.assertEqual(parallel.error_summary(), {"by_exception": {"ValueError": 4},
                                                       "by_policy": {"fail": 4}})
            with tempfile.TemporaryDirectory() as directory:
                parallel.export(Path(directory) / "out")
                loaded = wn.Results.load(Path(directory) / "out")
                self.assertEqual(loaded.trials, parallel.trials)
                self.assertEqual(loaded.replays, parallel.replays)
                self.assertEqual(loaded.manifest, json.loads(json.dumps(parallel.manifest)))

    def test_errors_propagate_in_both_backends(self):
        for backend in ("thread", "process"):
            with self.subTest(backend=backend):
                with self.assertRaisesRegex(ValueError, "intentional trial failure"):
                    wn.Experiment(make_scenario, {"fail": fail}).run(4, workers=2, backend=backend)
                with self.assertRaisesRegex(TypeError, "scenario factory must return a Scenario"):
                    wn.Experiment(invalid_scenario, {"idle": idle}).run(
                        4, workers=2, backend=backend, on_error="record")

    def test_auto_fallback_warns_and_explicit_process_fails_clearly(self):
        with patch("waspnest.experiment._process_payload", side_effect=TypeError("unserializable")):
            with self.assertLogs("waspnest.experiment", "WARNING") as log:
                result = self.experiment.run(3, workers=2)
            self.assertIn("Using thread workers instead of processes", log.output[0])
            self.assertEqual(result.manifest["execution"]["backend"], "thread")
            with self.assertRaisesRegex(ValueError, "backend='thread'"):
                self.experiment.run(3, workers=2, backend="process")

    @unittest.skipUnless(importlib.util.find_spec("cloudpickle"), "optional parallel extra not installed")
    def test_cloudpickle_supports_local_factories_in_processes(self):
        speed = 1.5

        def policy(agent_id, rng):
            return lambda observation: wn.Action(speed=speed)

        experiment = wn.Experiment(make_scenario, {"local": policy})
        self.assert_same(experiment.run(3, replay=True),
                         experiment.run(3, replay=True, workers=2, backend="process"))

    def test_validation_and_worker_cap(self):
        for workers in (0, -1, True, 1.5, "two"):
            with self.assertRaisesRegex(ValueError, "workers"):
                self.experiment.run(3, workers=workers)
        with self.assertRaisesRegex(ValueError, "backend"):
            self.experiment.run(3, backend="invalid")
        single = self.experiment.run(1, workers=100, backend="process")
        self.assertEqual(single.manifest["execution"], {"backend": "serial", "workers": 1})
        auto = self.experiment.run(3, workers=None, backend="thread")
        self.assertGreaterEqual(auto.manifest["execution"]["workers"], 1)
        self.assertLessEqual(auto.manifest["execution"]["workers"], 3)

    def test_sweep_passes_through_workers_and_handles_3d(self):
        spatial = wn.Scenario(wn.World3D(6, 6, 6), (wn.AgentState("a", 1, 1, z=1),), steps=2)
        scenarios = {"spatial": spatial, "planar": make_scenario}
        serial = wn.sweep(scenarios, {"idle": idle}, trials=3, seed=2, replay=True)
        parallel = wn.sweep(scenarios, {"idle": idle}, trials=3, seed=2, replay=True,
                            workers=2, backend="thread")
        self.assertEqual(list(parallel), ["planar", "spatial"])
        for name in serial:
            self.assert_same(serial[name], parallel[name])


if __name__ == "__main__":
    unittest.main()
