import math
import unittest
from dataclasses import replace
from tempfile import TemporaryDirectory

import waspnest as wn


def idle(agent_id, rng):
    return lambda observation: wn.Action()


class GeometryFailureTests(unittest.TestCase):
    def test_shared_sites_form_cliques_and_expand_adjacent_edges(self):
        graph = wn.DelaunayGraph()
        for z in (None, 2):
            with self.subTest(z=z):
                agents = tuple(wn.AgentState(i, x, 5, z=z) for i, x in
                               (("a", 1), ("b", 1), ("c", 2), ("d", 2), ("e", 3)))
                adjacent = {("a", "b"), ("a", "c"), ("a", "d"), ("b", "c"), ("b", "d"),
                            ("c", "d"), ("c", "e"), ("d", "e")}
                expected = sorted(adjacent | {(b, a) for a, b in adjacent})
                self.assertEqual(graph.edges(agents[::-1], 0), expected)
                self.assertFalse(graph.edges((), 0))
                self.assertFalse(graph.edges(agents[:1], 0))
                self.assertEqual(graph.edges(agents[:2], 0), [("a", "b"), ("b", "a")])

    def test_agents_clipped_to_same_corner_run_to_horizon(self):
        def walk(agent_id, rng):
            return lambda observation: wn.Action(speed=8, heading=-3 * math.pi / 4)

        scenario = wn.Scenario(wn.World(10, 10), (wn.AgentState("a", 1, 2), wn.AgentState("b", 2, 1)),
                               steps=3, stop_on_all_found=False, neighbor_topology=wn.DelaunayGraph())
        results = wn.Experiment(scenario, {"walk": walk}).run(replay=True)
        self.assertEqual(results.trials[0].termination, "horizon")
        self.assertEqual([(a.x, a.y) for a in results.replays[0].snapshots[-1].agents], [(0, 0), (0, 0)])

    def test_separation_respects_boundaries_and_is_deterministic(self):
        cases = (
            (wn.World(5, 5), (0, 0)),
            (wn.World(5, 5, obstacles=(wn.RectangleObstacle(1, 1, 4, 4),)), (1, 3)),
            (wn.World3D(5, 5, 5), (0, 0, 0)),
        )
        for world, point in cases:
            with self.subTest(world=world):
                x, y, *altitude = point
                z = altitude[0] if altitude else None
                a, b = (wn.AgentState(i, x, y, z=z) for i in ("a", "b"))
                scenario = wn.Scenario(world, (b, a), min_separation_m=1.0, collision_radius_m=0.5)
                frame = wn.Simulation(scenario, idle).step()
                self.assertEqual(frame, wn.Simulation(replace(scenario, agents=(a, b)), idle).step())
                positions = [((a.x, a.y, a.z) if a.z is not None else (a.x, a.y)) for a in frame.agents]
                self.assertAlmostEqual(math.dist(*positions), 1.0)
                self.assertTrue(all(world.contains(*point) for point in positions))
                self.assertEqual(frame.collisions, (("a", "b"),))
                self.assertEqual(wn.Scenario.from_dict(scenario.to_dict()), scenario)


class ErrorAnalysisTests(unittest.TestCase):
    @staticmethod
    def results():
        def trial(policy, index, outcome, time, success_time=None):
            return wn.Trial(policy, index, index, outcome, success_time is not None, time,
                            None, (), 0.0, (), 0, 0, 0, first_success_s=success_time)

        return wn.Results({"policies": {"A": {}, "B": {}}}, (
            trial("A", 0, "all_found", 2, 2), trial("B", 0, "error:ValueError", 1),
            trial("A", 1, "horizon", 3), trial("B", 1, "all_found", 2, 2),
            trial("A", 2, "error:TypeError", 3), trial("B", 2, "all_found", 2, 2),
        ))

    def test_summary_and_error_counts_survive_export(self):
        results = self.results()
        with TemporaryDirectory() as directory:
            restored = wn.Results.load(results.export(directory))
        rows = wn.summarize(restored)
        self.assertEqual(rows["A"]["success_rate"], 1 / 3)
        self.assertEqual(rows["A"]["success_rate_excluding_errors"], 1 / 2)
        self.assertEqual(rows["A"]["valid_trials"], 2)
        self.assertEqual(rows["A"]["error_rate"], 1 / 3)
        self.assertEqual(rows["B"]["success_rate_excluding_errors"], 1)
        self.assertEqual(restored.error_summary(),
                         {"by_exception": {"ValueError": 1, "TypeError": 1}, "by_policy": {"A": 1, "B": 1}})

    def test_paired_analyses_keep_pairs_intact(self):
        results = self.results()
        for analyze in (wn.paired_difference, wn.mcnemar_exact):
            with self.assertRaisesRegex(ValueError, "recorded trial errors"):
                analyze(results, "A", "B")
            self.assertEqual(analyze(results, "A", "B", errors="exclude")["pairs"], 1)
            self.assertEqual(analyze(results, "A", "B", errors="include")["pairs"], 3)
        self.assertEqual(wn.paired_difference(results, "A", "B", errors="exclude")["mean_a_minus_b"], -1)
        self.assertEqual(wn.mcnemar_exact(results, "A", "B", errors="exclude")["only_b"], 1)
        all_error_pairs = replace(results, trials=results.trials[:2])
        self.assertIsNone(wn.paired_difference(all_error_pairs, "A", "B", errors="exclude")["mean_a_minus_b"])
        self.assertIsNone(wn.mcnemar_exact(all_error_pairs, "A", "B", errors="exclude")["p_value"])

    def test_kaplan_meier_excludes_errored_censoring_times(self):
        results = self.results()
        with self.assertRaisesRegex(ValueError, "recorded trial errors"):
            wn.kaplan_meier(results, "A")
        self.assertAlmostEqual(wn.kaplan_meier(results, "A", errors="include")[0][1], 1 / 3)
        self.assertEqual(wn.kaplan_meier(results, "A", errors="exclude"), [(2, 0.5)])
        self.assertEqual(wn.kaplan_meier(results, "B", errors="exclude"), [(2, 1.0)])

    def test_large_batch_warns_once_before_propagating_policy_error(self):
        def fail(agent_id, rng):
            raise RuntimeError("test error")

        scenario = wn.Scenario(wn.World(5, 5), (wn.AgentState("a", 1, 1),))
        with self.assertLogs("waspnest.experiment", level="WARNING") as log:
            with self.assertRaisesRegex(RuntimeError, "test error"):
                wn.Experiment(scenario, {"fail": fail}).run(1000)
        self.assertEqual(len(log.output), 1)
        self.assertIn("on_error='raise'", log.output[0])
