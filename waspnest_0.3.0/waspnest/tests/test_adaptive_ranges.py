"""Adaptive ranges and directed radio packets use the same simulation tick."""
import json
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import waspnest as w


def scenario(**kwargs):
    settings = dict(neighbor_topology=w.Complete(), neighbor_radius_m=2.0,
                    communication=w.Network(w.Complete(), radius_m=2),
                    steps=5, stop_on_all_found=False)
    settings.update(kwargs)
    return w.Scenario(w.World(30, 30),
                      (w.AgentState("c", 8, 1), w.AgentState("b", 4, 1),
                       w.AgentState("a", 1, 1)), **settings)


def run(sc, commands):
    seen = {a.id: [] for a in sc.agents}

    def factory(agent_id, rng):
        def act(obs):
            seen[agent_id].append(obs)
            return commands(agent_id, obs)
        return act

    sim = w.Simulation(sc, factory)
    frames = [sim.snapshot]
    while sim.termination is None:
        frames.append(sim.step())
    return sim, frames, seen


class AdaptiveRangeTests(unittest.TestCase):
    def test_independent_radii_persist_and_reset(self):
        sc = scenario(profiles=(w.AgentProfile("b", neighbor_radius_m=4),))

        def command(i, o):
            change = {("a", 0): 3, ("a", 2): 0, ("b", 1): 2}.get((i, o.step))
            return w.Action(neighbor_radius_m=change)

        sim, frames, seen = run(sc, command)
        self.assertEqual(w.Scenario.from_dict(sc.to_dict()), sc)
        self.assertEqual([tuple(p.id for p in o.neighbors) for o in seen["a"]],
                         [(), ("b",), ("b",), (), ()])
        self.assertEqual([tuple(p.id for p in o.neighbors) for o in seen["b"]],
                         [("a", "c"), ("a", "c"), (), (), ()])
        self.assertEqual([o.neighbor_radius_m for o in seen["a"]], [2, 3, 3, 0, 0])
        self.assertEqual(dict(frames[1].neighbor_radii), {"a": 3, "b": 4, "c": 2})
        self.assertEqual(dict(sim.reset().neighbor_radii), {"a": 2, "b": 4, "c": 2})

    def test_explicit_reset_restores_unbounded_initial_radius(self):
        sc = scenario(neighbor_radius_m=None)
        def command(i, o):
            return w.Action(neighbor_radius_m=0 if o.step == 0 else None,
                            reset_neighbor_radius=o.step == 1)
        _, _, seen = run(sc, command)
        self.assertEqual([o.neighbor_radius_m for o in seen["a"]], [None, 0, None, None, None])
        self.assertEqual([len(o.neighbors) for o in seen["a"]], [2, 0, 2, 2, 2])
        with self.assertRaises(ValueError):
            w.Action(neighbor_radius_m=1, reset_neighbor_radius=True)

    def test_delay_uses_sample_tick_radius_and_geometry(self):
        sc = scenario(neighbor_mode="relative", neighbor_delay_steps=2)

        def command(i, o):
            return w.Action(neighbor_radius_m=3 if i == "a" and o.step == 0 else
                            0 if i == "a" and o.step == 1 else None)

        _, _, seen = run(sc, command)
        view = seen["a"]
        self.assertEqual([o.neighbor_sample_step for o in view], [None, None, 0, 1, 2])
        self.assertEqual([o.neighbor_sample_radius_m for o in view], [None, None, 2, 3, 0])
        self.assertEqual([tuple(p.id for p in o.relative_neighbors) for o in view],
                         [(), (), (), ("b",), ()])
        self.assertEqual(view[3].neighbor_radius_m, 0)

    def test_radius_uses_spatial_distance_and_keeps_topology(self):
        sc = w.Scenario(w.World3D(10, 10, 10),
                        (w.AgentState("a", 1, 1, z=1), w.AgentState("b", 1, 1, z=4),
                         w.AgentState("c", 1, 1, z=2)),
                        neighbor_topology=w.FixedGraph((("a", "b"),), directed=True),
                        neighbor_radius_m=2, steps=3, stop_on_all_found=False)
        _, _, seen = run(sc, lambda i, o: w.Action(neighbor_radius_m=3 if i == "a" else None))
        self.assertEqual(seen["a"][0].neighbors, ())
        self.assertEqual(tuple(p.id for p in seen["a"][1].neighbors), ("b",))
        self.assertEqual(seen["b"][1].neighbors, ())

    def test_targeted_boundary_send_before_motion_and_one_shot_radius(self):
        graph = w.FixedGraph((("a", "b"), ("a", "c"), ("b", "a")), directed=True)
        sc = scenario(communication=w.Network(graph, radius_m=1, delay_steps=1))

        def command(i, o):
            if i == "a" and o.step == 0:
                return w.Action(speed=5, heading=math.pi, broadcast="request",
                                broadcast_radius_m=7, recipient_ids={"c", "b"}, request_id="a:0")
            if i == "a" and o.step == 1:
                return w.Action(broadcast="default")
            if i == "b" and o.step == 2:
                return w.Action(broadcast="reply", broadcast_radius_m=4,
                                recipient_ids="a", request_id=o.inbox[0].request_id)
            return w.Action()

        sim, frames, seen = run(sc, command)
        self.assertEqual(frames[1].attempts, (("a", "b"), ("a", "c")))
        self.assertEqual(frames[2].attempts, ())
        self.assertEqual(frames[2].transmissions[0].radius_m, 1)
        self.assertEqual(frames[3].delivered, (("a", "b", 0), ("a", "c", 0)))
        message, = seen["b"][2].inbox
        self.assertEqual((message.request_id, message.radius_m, message.recipient_ids),
                         ("a:0", 7, ("b", "c")))
        self.assertEqual([m.text for m in seen["a"][4].inbox], ["reply"])
        self.assertEqual(sim.sent_count, 3)

    def test_targets_respect_link_range_and_budget_and_loss(self):
        graph = w.FixedGraph((("a", "b"), ("a", "c")), directed=True)
        sc = scenario(communication=w.Network(graph, radius_m=1, bytes_per_step_per_sender=1))

        def command(i, o):
            if i != "a":
                return w.Action()
            if o.step == 0:
                return w.Action(broadcast="x", broadcast_radius_m=7, recipient_ids={"c", "b"})
            if o.step == 1:
                return w.Action(broadcast="x", broadcast_radius_m=3, recipient_ids="c")
            if o.step == 2:
                return w.Action(broadcast="x", broadcast_radius_m=7, recipient_ids="a")
            return w.Action()

        sim, frames, _ = run(sc, command)
        self.assertEqual([f.attempts for f in frames[1:4]], [(("a", "b"), ("a", "c")), (), ()])
        self.assertEqual((sim.sent_count, sim.received_count, sim.dropped_bandwidth_count), (2, 1, 1))
        self.assertEqual(frames[2].delivered, (("a", "b", 0),))
        lost, _, _ = run(replace(sc, communication=replace(sc.communication, loss=1)), command)
        self.assertEqual((lost.sent_count, lost.received_count), (2, 0))

    def test_legacy_range_link_and_export_roundtrip(self):
        sc = scenario(communication=w.RangeLink(1))
        def factory(i, rng):
            return lambda o: w.Action(neighbor_radius_m=3,
                                      broadcast="ping", broadcast_radius_m=3,
                                      recipient_ids="b", request_id=str(o.step)) if i == "a" else w.Action()
        results = w.Experiment(sc, {"adaptive": factory}).run(replay=True)
        with TemporaryDirectory() as d:
            path = results.export(d)
            loaded = w.Results.load(path)
            self.assertEqual(loaded.replays, results.replays)
            self.assertEqual(loaded.trials, results.trials)
            # Older replay files do not have the new metadata.
            replay_file = Path(path) / "replay.jsonl"
            rows = [json.loads(line) for line in replay_file.read_text().splitlines()]
            for row in rows:
                for key in ("neighbor_radii", "transmissions", "delivered_messages"):
                    del row[key]
            replay_file.write_text("\n".join(json.dumps(r) for r in rows))
            old = w.Results.load(path).replays[0].snapshots
            self.assertEqual(old[2].delivered, (("a", "b", 0),))
            self.assertEqual(old[2].delivered_messages, ())

    def test_invalid_metadata(self):
        for kwargs in ({"neighbor_radius_m": -1}, {"broadcast_radius_m": math.nan},
                       {"broadcast_radius_m": True}, {"recipient_ids": [""]},
                       {"recipient_ids": 3}, {"request_id": ""}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                w.Action(broadcast="x", **kwargs)
        with self.assertRaises(ValueError):
            w.Action(recipient_ids="a")
        with self.assertRaisesRegex(ValueError, "unknown message recipient"):
            run(scenario(), lambda i, o: w.Action(broadcast="x", recipient_ids="missing"))
        with self.assertRaisesRegex(ValueError, "neighbor_topology"):
            run(scenario(neighbor_topology=None, neighbor_radius_m=None),
                lambda i, o: w.Action(neighbor_radius_m=1))


if __name__ == "__main__":
    unittest.main()
