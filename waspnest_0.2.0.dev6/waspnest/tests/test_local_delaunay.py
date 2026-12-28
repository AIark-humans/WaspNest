import importlib.util
import math
import unittest
from random import Random

import waspnest as wn


class LocalDelaunayTests(unittest.TestCase):
    def test_tiny_and_collinear_neighborhoods(self):
        a, b, c = (wn.AgentState(agent, x, 1) for agent, x in (("a", 0), ("b", 1), ("c", 3)))
        graph = wn.LocalDelaunay(2)
        self.assertEqual(graph.edges((), 0), [])
        self.assertEqual(graph.edges((a,), 0), [])
        self.assertEqual(graph.edges((a, b), 0), [("a", "b"), ("b", "a")])
        self.assertEqual(graph.edges((a, b, c), 0), [("a", "b"), ("b", "a"), ("b", "c"), ("c", "b")])

    def test_expanding_radius_stops_at_first_qualifying_neighborhood(self):
        agents = tuple(wn.AgentState(i, x, 1) for i, x in (("a", 0), ("b", 1), ("c", 3)))
        directed = wn.LocalDelaunay(0, expand=(0, 0.5, 2.5, 1))
        arcs = {("a", "b"), ("b", "a"), ("c", "b")}
        self.assertEqual(set(directed.edges(agents, 0)), arcs)
        mutual = wn.LocalDelaunay(0, expand=directed.expand, mode="mutual")
        union = wn.LocalDelaunay(0, expand=directed.expand, mode="union")
        self.assertEqual(set(mutual.edges(agents, 1)), arcs - {("c", "b")})
        self.assertEqual(set(union.edges(agents, 0)), arcs | {("b", "c")})
        self.assertEqual(wn.Network.from_dict(wn.Network(union).to_dict()), wn.Network(union))

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy is required for Delaunay meshes")
    def test_random_global_edges_in_range_are_included(self):
        for spatial in (False, True):
            for seed in range(3):
                with self.subTest(spatial=spatial, seed=seed):
                    rng = Random(seed)
                    points = {str(i): tuple(rng.uniform(1, 19) for _ in range(3 if spatial else 2))
                              for i in range(24)}
                    agents = tuple(wn.AgentState(i, pos[0], pos[1], z=pos[2] if spatial else None)
                                   for i, pos in points.items())
                    full = set(wn.DelaunayGraph().edges(agents, 0))
                    self.assertEqual(set(wn.LocalDelaunay(40).edges(agents, 0)), full)
                    local = set(wn.LocalDelaunay(5).edges(agents, 0))
                    in_range = {(a, b) for a, b in full if math.dist(points[a], points[b]) <= 5}
                    self.assertLessEqual(in_range, local)
                    self.assertTrue(all(math.dist(points[a], points[b]) <= 5 for a, b in local))

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy is required for Delaunay meshes")
    def test_coplanar_and_coincident_sites(self):
        agents = tuple(wn.AgentState(str(i), x, y, z=2) for i, (x, y) in
                       enumerate(((1, 1), (1, 1), (1, 3), (4, 2), (4, 4))))
        arcs = set(wn.LocalDelaunay(2).edges(agents, 0))
        self.assertEqual(arcs, {("0", "1"), ("1", "0"), ("0", "2"), ("2", "0"), ("1", "2"),
                                ("2", "1"), ("3", "4"), ("4", "3")})
        self.assertEqual(wn.LocalDelaunay(20).edges(agents, 0), wn.DelaunayGraph().edges(agents, 0))

    @unittest.skipUnless(importlib.util.find_spec("scipy"), "SciPy is required for Delaunay meshes")
    def test_discrepancy_measures_only_local_arcs_missing_globally(self):
        rng = Random(0)
        agents = tuple(wn.AgentState(str(i), rng.uniform(1, 19), rng.uniform(1, 19)) for i in range(24))

        def idle(agent_id, random):
            return lambda obs: wn.Action()

        for radius in (5.0, 40.0):
            with self.subTest(radius=radius):
                topology = wn.LocalDelaunay(radius)
                scenario = wn.Scenario(wn.World(20, 20), agents, steps=2, neighbor_topology=topology)
                results = wn.Experiment(scenario, {"idle": idle},
                                        metrics={"discrepancy": wn.graph_discrepancy()}).run()
                local = set(topology.edges(agents, 0))
                extra = local - set(wn.DelaunayGraph().edges(agents, 0))
                actual = results.trials[0].metrics["discrepancy"]
                self.assertAlmostEqual(actual, len(extra) / len(local))
                self.assertEqual(actual > 0, radius == 5.0)
