"""Replay-viewer regressions using the off-screen Matplotlib backend."""
import importlib.util
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import waspnest as wn
from waspnest.viewer import ReplayViewer


def move(agent_id, rng):
    def policy(obs):
        return wn.Action(speed=2, pitch=0.5 if obs.self_state.z is not None else None)
    return policy


def scenario(spatial):
    if spatial:
        world = wn.World3D(10, 10, 10, (wn.BoxObstacle(6, 6, 0, 8, 8, 5),))
    else:
        world = wn.World(10, 10, (wn.RectangleObstacle(6, 6, 8, 8),))
    start_z = 2 if spatial else None
    return wn.Scenario(world, (wn.AgentState("a", 1, 1, z=start_z),),
                       (wn.RescueObject("r", 4, 4, vx=1, z=start_z),), steps=2,
                       stop_on_all_found=False)


@unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib is optional")
class ReplayViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import matplotlib.pyplot as plt

        plt.switch_backend("Agg")
        cls.plt = plt

    def viewer(self, source, **kwargs):
        viewer = ReplayViewer(source, **kwargs)
        self.addCleanup(self.plt.close, viewer.figure)
        return viewer

    def test_mixed_export_loads_and_switches_projection_per_trial(self):
        scenarios = iter((scenario(False), scenario(True)))
        results = wn.Experiment(lambda _: next(scenarios), {"Search": move}).run(2, replay=True)
        with TemporaryDirectory() as directory:
            exported = results.export(directory)
            viewer = self.viewer(exported)
            selected = self.viewer(exported, policy="Search", trial=1)
        self.assertEqual(viewer._scene.axes.name, "rectilinear")
        self.assertEqual(len(viewer._scene.axes.patches), 2)  # boundary and obstacle
        viewer.seek(1.5)
        viewer.select(1)
        self.assertEqual(viewer.time_s, 0.0)
        self.assertEqual(viewer._scene.axes.name, "3d")
        self.assertTrue(viewer._scene.axes.collections)  # solid box
        self.assertEqual(viewer.replay, selected.replay)
        viewer.select(0)
        self.assertEqual(viewer._scene.axes.name, "rectilinear")

    def test_playback_scrubbing_interpolates_both_projections(self):
        for spatial in (False, True):
            with self.subTest(spatial=spatial):
                results = wn.Experiment(scenario(spatial), {"Search": move}).run(replay=True)
                viewer = self.viewer(results)
                frames = viewer.replay.snapshots
                viewer._timeline.set_val(0.25)  # half way to the first completed step
                self.assertEqual(viewer.time_s, 0.5)
                agent, following = (frame.agents[0] for frame in frames[:2])
                marker = viewer._scene._agents[agent.id]
                values = marker.get_data_3d() if spatial else marker.get_data()
                expected = ((agent.x+following.x)/2, (agent.y+following.y)/2)
                if spatial:
                    expected += ((agent.z+following.z)/2,)
                for actual, target in zip(values, expected, strict=True):
                    self.assertAlmostEqual(actual[0], target)
                obj = viewer._scene._objects["r"]
                position = obj.get_data_3d() if spatial else obj.get_data()
                self.assertAlmostEqual(position[0][0], 4.5)
                viewer._nudge(1)
                self.assertEqual(viewer.time_s, 1.0)
                viewer._nudge(-1)
                self.assertEqual(viewer.time_s, 0.0)

    def test_timer_stops_at_end_and_can_restart(self):
        viewer = self.viewer(wn.Experiment(scenario(True), {"Search": move}).run(replay=True))
        with patch("waspnest.viewer.perf_counter", side_effect=(1.0, 1.5, 3.5, 4.0)):
            viewer.play()
            viewer._advance()
            self.assertEqual(viewer.time_s, 0.5)
            self.assertTrue(viewer.playing)
            viewer._advance()
            self.assertEqual(viewer.time_s, 2.0)
            self.assertFalse(viewer.playing)
            viewer.play()
            self.assertEqual(viewer.time_s, 0.0)
            self.assertTrue(viewer.playing)

    def test_single_snapshot_and_results_without_recordings(self):
        exp = wn.Experiment(scenario(True), {"Search": move})
        with self.assertRaisesRegex(ValueError, "replay=True"):
            self.viewer(exp.run())
        replay = exp.run(replay=True).replays[0]
        viewer = self.viewer(wn.Replay(replay.policy, replay.index, replay.snapshots[:1]))
        viewer.play()
        viewer.seek(10)
        self.assertFalse(viewer.playing)
        self.assertEqual(viewer.time_s, 0.0)
