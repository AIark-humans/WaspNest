"""Regressions across the shared simulation's planar and volumetric paths."""
import importlib.util
import json
import math
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest

import waspnest as wn


def idle(agent_id, rng):
    return lambda obs: wn.Action()


class SpatialSimulationTests(unittest.TestCase):
    def test_pitch_speed_limit_and_move_before_turn(self):
        def climb(agent_id, rng):
            return lambda obs: wn.Action(speed=20, pitch=math.pi/2)

        def step(move_before_turn):
            scenario = wn.Scenario(wn.World3D(30, 30, 30), (wn.AgentState("a", 5, 5, z=5),),
                                   dt=2, max_speed=2, max_turn_rate=math.pi/8,
                                   move_before_turn=move_before_turn)
            return wn.Simulation(scenario, climb).step().agents[0]

        after = step(False)
        self.assertAlmostEqual(after.x, 5 + math.sqrt(8))
        self.assertAlmostEqual(after.z, 5 + math.sqrt(8))
        self.assertEqual(after.pitch, math.pi/4)
        before = step(True)
        self.assertEqual((before.x, before.y, before.z, before.pitch), (9, 5, 5, math.pi/4))

    def test_objects_climb_and_collisions_use_swept_3d_distance(self):
        def move(agent_id, rng):
            pitch = math.pi/2 if agent_id == "a" else -math.pi/2
            return lambda obs: wn.Action(speed=6, pitch=pitch, scan=False)

        for peer_x, expected in ((5, (("a", "b"),)), (7, ())):
            with self.subTest(peer_x=peer_x):
                scenario = wn.Scenario(
                    wn.World3D(10, 10, 11), (wn.AgentState("a", 5, 5, z=2), wn.AgentState("b", peer_x, 5, z=8)),
                    (wn.RescueObject("o", 0, 0, z=9, vz=10),), collision_radius_m=1)
                snap = wn.Simulation(scenario, move).step()
                self.assertEqual(snap.collisions, expected)
                self.assertEqual(snap.object_positions, (("o", 0, 0, 11),))

    def test_solid_boxes_and_interior_terrain_crossings(self):
        world = wn.World3D(10, 10, 10, obstacles=(wn.BoxObstacle(3, 3, 2, 7, 7, 6),))
        self.assertEqual(wn.World3D.from_dict(world.to_dict()), world)
        self.assertEqual(world.resolve_move(5, 5, 9, 5, 5, 1), (5, 5, 6))
        self.assertEqual(world.resolve_move(1, 5, 7, 9, 5, 7), (9, 5, 7))
        self.assertEqual(world.resolve_move(1, 5, 1, 9, 5, 1), (9, 5, 1))
        self.assertTrue(world.line_of_sight((1, 5, 6), (9, 5, 6)))
        self.assertFalse(world.line_of_sight((1, 5, 5), (9, 5, 5)))
        terrain = wn.TerrainGrid(((0, 8), (8, 0)))
        world = wn.World3D(10, 10, 10, terrain=terrain)
        self.assertEqual(wn.World3D.from_dict(world.to_dict()), world)
        start, end = (0, 0, 2), (10, 10, 2)
        self.assertFalse(world.line_of_sight(start, end))
        hit = world.resolve_move(*start, *end)
        self.assertTrue(world.contains(*hit))
        self.assertAlmostEqual(hit[0], 5*(1 - math.sqrt(0.5)))
        self.assertAlmostEqual(hit[1], hit[0])
        self.assertAlmostEqual(hit[2], 2)
        again = world.resolve_move(*hit, *end)
        self.assertAlmostEqual(again[0], hit[0])

    def test_endpoint_and_swept_sensors_measure_elevation(self):
        agent = wn.AgentState("a", 5, 5, z=5)
        objects = (wn.RescueObject("near", 5, 5, z=6), wn.RescueObject("far", 5, 5, z=8))
        for sensor in (wn.IdealSensor(2), wn.DetectionSensor(2, probability=1)):
            scenario = wn.Scenario(wn.World3D(10, 10, 12), (agent,), objects, sensor=sensor)
            hits = dict(wn.Simulation(scenario, idle).step().detections)["a"]
            self.assertEqual(hits, (wn.Detection("near", 5, 5, 1, z=6),))

        target = wn.RescueObject("r", 5, 5, z=1, vz=8)
        scenario = wn.Scenario(wn.World3D(10, 10, 12), (agent,), (target,), sensor=wn.SweptSensor(1))
        self.assertEqual(dict(wn.Simulation(scenario, idle).step().detections)["a"],
                         (wn.Detection("r", 5, 5, 3/8, z=4),))

        world = wn.World3D(12, 12, 12, obstacles=(wn.BoxObstacle(3, 3, 2, 7, 7, 6),))
        for elevation, visible in ((5, False), (7, True)):
            scenario = wn.Scenario(world, (wn.AgentState("a", 1, 5, z=elevation),),
                                   (wn.RescueObject("r", 9, 5, z=elevation),), sensor=wn.IdealSensor(10))
            hits = dict(wn.Simulation(scenario, idle).step().detections)["a"]
            self.assertEqual(bool(hits), visible)

    def test_neighbors_and_links_use_3d_geometry(self):
        agents = (wn.AgentState("a", 5, 5, z=2, pitch=math.pi/2),
                  wn.AgentState("b", 5, 5, z=6), wn.AgentState("c", 8, 5, z=2))
        seen = []

        def broadcast(agent_id, rng):
            def tick(obs):
                if agent_id == "a":
                    seen.append(tuple(neighbor.id for neighbor in obs.neighbors))
                return wn.Action(broadcast="hello")
            return tick

        scenario = wn.Scenario(wn.World3D(12, 12, 12), agents, communication=wn.RangeLink(3.5),
                               neighbor_topology=wn.Complete(), neighbor_fov_rad=math.pi/2)
        snap = wn.Simulation(scenario, broadcast).step()
        self.assertEqual(seen, [("b",)])
        self.assertEqual(snap.attempts, (("a", "c"), ("c", "a")))
        self.assertIn(("a", "c"), wn.KNearest(1).edges(agents, 0))

    def test_bearing_camera_and_triangulation_share_body_frame(self):
        a = wn.AgentState("a", 0, 0, heading=math.pi/4, pitch=0.5, z=1)
        b = wn.AgentState("b", 0, 8, heading=-math.pi/4, pitch=0.3, z=3)
        obj = wn.RescueObject("r", 5, 5, z=7)
        camera = wn.BearingCamera(20, math.tau)

        def read(observer):
            return camera.observe_bearings(observer, (obj,), 0, 1, Random(0), Random(1))[0].measurement

        first, second = read(a), read(b)
        self.assertIsNotNone(first.elevation_rad)
        for actual, expected in zip(wn.triangulate(a, first, b, second), (5, 5, 7), strict=True):
            self.assertAlmostEqual(actual, expected)
        self.assertIsNone(wn.triangulate(a, first, wn.AgentState("c", a.x, a.y, a.heading,
                                                               z=a.z, pitch=a.pitch), first))

        a = wn.AgentState("a", 1, 1, z=1)
        overhead = wn.RescueObject("above", 1, 1, z=5)
        forward = wn.RescueObject("ahead", 5, 1, z=1)
        camera = wn.BearingCamera(10, 0.2, pitch_rad=math.pi/2, false_alarm_rate_hz=5)
        hits = camera.observe_bearings(a, (overhead, forward), 0, 1, Random(0), Random(1))
        self.assertEqual([h.object_id for h in hits if h.object_id is not None], ["above"])
        self.assertTrue(all(hit.measurement.elevation_rad >= math.pi/2 - 0.1 for hit in hits))

    def test_experiment_round_trips_and_scores_vertical_errors(self):
        scenario = wn.Scenario(
            wn.World3D(10, 10, 10, min_z=-2), (wn.AgentState("a", 1, 1, z=1),),
            (wn.RescueObject("r", 1, 1, z=6),), steps=3, stop_on_all_found=False,
            sensor=wn.BearingCamera(10, math.pi, pitch_rad=0.2),
            pose_noise=wn.PoseNoise(pitch_std_rad=0.3), pose_drift=wn.PoseDrift(0.05),
            motion_noise=wn.MotionNoise(vertical_wind_mps=1))

        def report(agent_id, rng):
            return lambda obs: wn.Action(fix=wn.PositionFix(1, 1, obs.time_s, z=2))

        experiment = wn.Experiment(scenario, {"report": report}, metrics={
            "fix": wn.fix_error(), "position": wn.pose_error(), "pitch": wn.pose_error(component="pitch")})
        results = experiment.run(1, replay=True)
        self.assertEqual(results.trials[0].metrics["fix"], 4)
        self.assertGreater(results.trials[0].metrics["position"], 0)
        self.assertGreater(results.trials[0].metrics["pitch"], 0)
        self.assertEqual(results.replays[0].snapshots[-1].agents[0].z, 4)
        self.assertEqual(results.replays, experiment.run(1, replay=True).replays)
        self.assertEqual(wn.Scenario.from_dict(json.loads(json.dumps(scenario.to_dict()))), scenario)
        with TemporaryDirectory() as directory:
            self.assertEqual(wn.Results.load(results.export(directory)), results)

    def test_planar_world_and_legacy_replay_shape(self):
        scenario = wn.Scenario(wn.World(10, 10), (wn.AgentState("a", 1, 1, height_agl_m=8),),
                               (wn.RescueObject("r", 1, 1),), sensor=wn.IdealSensor(0))
        config = scenario.to_dict()
        for entity in config["agents"] + config["objects"]:
            for field in ("z", "vz", "pitch"):
                entity.pop(field, None)
        self.assertEqual(wn.Scenario.from_dict(config), scenario)
        results = wn.Experiment(scenario, {"idle": idle}).run(1, replay=True)
        with TemporaryDirectory() as directory:
            results.export(directory)
            path = Path(directory) / "replay.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            for row in rows:
                for agent in row["agents"]:
                    del agent["z"], agent["pitch"]
                for _, detections in row["detections"]:
                    for detection in detections:
                        del detection["z"]
            path.write_text("\n".join(json.dumps(row) for row in rows))
            self.assertEqual(wn.Results.load(directory), results)
        self.assertEqual(results.replays[0].snapshots[-1].object_positions, (("r", 1, 1),))

    def test_world_dimension_mismatches_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "z coordinates"):
            wn.Scenario(wn.World3D(10, 10, 10), (wn.AgentState("a", 1, 1),))
        with self.assertRaisesRegex(ValueError, "z coordinates"):
            wn.Scenario(wn.World(10, 10), (wn.AgentState("a", 1, 1, z=1),))
        scenario = wn.Scenario(wn.World3D(10, 10, 10), (wn.AgentState("a", 1, 1, z=1),))
        with self.assertRaisesRegex(ValueError, "fix coordinates"):
            wn.Simulation(scenario, lambda *_: lambda obs: wn.Action(fix=wn.PositionFix(1, 1, 0))).step()

    def test_custom_world_implements_spatial_geometry_through_the_same_runner(self):
        class CustomWorld:
            dimension = 3

            def contains(self, x, y, z):
                return z <= 3

            def resolve_move(self, x, y, z, target_x, target_y, target_z):
                return target_x, target_y, min(target_z, 3)

            def line_of_sight(self, start, end):
                return start[2] == end[2]

            def to_dict(self):
                return {"kind": "custom", "dimension": self.dimension}

        scenario = wn.Scenario(CustomWorld(), (wn.AgentState("a", 1, 1, z=1),),
                               (wn.RescueObject("r", 1, 1, z=2),), sensor=wn.IdealSensor(5))
        restored = wn.Scenario.from_dict(scenario.to_dict(), world_loader=lambda spec: CustomWorld())
        runner = wn.Simulation(restored, lambda *_: lambda obs: wn.Action(speed=10, pitch=math.pi/2))
        snap = runner.step()
        self.assertEqual(snap.agents[0].z, 3)
        self.assertEqual(dict(snap.detections)["a"], ())

    def test_delaunay_links_vertical_collinear_sites(self):
        sites = tuple(wn.AgentState(str(i), 0, 0, z=i) for i in range(4))
        arcs = wn.DelaunayGraph().edges(sites, 0)
        self.assertEqual(arcs, [("0", "1"), ("1", "0"), ("1", "2"),
                                ("2", "1"), ("2", "3"), ("3", "2")])

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy is required for Delaunay meshes")
    def test_delaunay_meshes_in_a_vertical_plane_and_in_volume(self):
        plane = [(0, 0, 0), (0, 4, 0), (0, 0, 4), (0, 1, 1)]
        volume = plane[:3] + [(4, 0, 0), (0.5, 0.5, 0.5)]
        for coords in (plane, volume):
            sites = tuple(wn.AgentState(str(i), x, y, z=z) for i, (x, y, z) in enumerate(coords))
            arcs = wn.DelaunayGraph().edges(sites, 0)
            self.assertEqual(len(arcs), len(sites)*(len(sites)-1))
