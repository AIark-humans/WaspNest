import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import waspnest as wn


def scenario(network, *, dt=1.0, steps=5, agents=None):
    if agents is None:
        agents = (wn.AgentState("a", 1, 2), wn.AgentState("b", 2, 2))
    return wn.Scenario(wn.World(20, 20), agents, communication=network,
                       dt=dt, steps=steps, stop_on_all_found=False)


class ChannelModelTests(unittest.TestCase):
    def test_seconds_delay_preserves_elapsed_delivery_time(self):
        for dt in (1.0, 0.5):
            with self.subTest(dt=dt):
                received_times = []

                def policy(agent_id, rng):
                    def act(obs):
                        if obs.inbox:
                            received_times.append(obs.time_s)
                        return wn.Action(broadcast="ping" if agent_id == "a" and obs.step == 0 else None)
                    return act

                sc = scenario(wn.Network(wn.Complete(), delay_s=2.0), dt=dt)
                results = wn.Experiment(sc, {"send": policy}).run()
                self.assertEqual(received_times, [2.0])
                config = results.manifest["scenario"]["communication"]
                self.assertEqual(config["effective_delay_steps"], round(2.0 / dt))
                self.assertEqual(config["effective_delay_s"], 2.0)
                self.assertEqual(wn.Scenario.from_dict(results.manifest["scenario"]), sc)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            wn.Network(wn.Complete(), delay_steps=0, delay_s=1.0)
        with self.assertRaisesRegex(ValueError, "multiple"):
            scenario(wn.Network(wn.Complete(), delay_s=0.75), dt=0.5)

    def test_budget_counts_utf8_attempts_and_resets_per_sender_per_tick(self):
        def send(agent_id, rng):
            return lambda obs: wn.Action(broadcast="é🙂" if agent_id == "a" and obs.step < 2 else None)

        agents = tuple(wn.AgentState(name, i, 5) for i, name in enumerate("adcb"))
        network = wn.Network(wn.Complete(), bytes_per_step_per_sender=6)
        results = wn.Experiment(scenario(network, steps=3, agents=agents), {"send": send}).run(replay=True)
        trial = results.trials[0]
        self.assertEqual((trial.sent_count, trial.sent_bytes), (6, 36))
        self.assertEqual((trial.received_count, trial.received_bytes), (2, 12))
        self.assertEqual(trial.dropped_bandwidth_count, 4)
        received = [entry for frame in results.replays[0].snapshots for entry in frame.delivered]
        self.assertEqual(received, [("a", "b", 0), ("a", "b", 1)])

        with TemporaryDirectory() as directory:
            path = results.export(directory)
            self.assertEqual(wn.Results.load(path).trials, results.trials)
            csv_path = path / "trials.csv"
            legacy = self._legacy_csv(csv_path)
            csv_path.write_bytes(legacy)
            restored = wn.Results.load(path).trials[0]
        self.assertEqual(restored.sent_count, 6)
        self.assertEqual((restored.sent_bytes, restored.received_bytes, restored.dropped_bandwidth_count), (0, 0, 0))

    def test_loss_curve_uses_send_time_distances(self):
        curve = wn.DetectionCurve((1, 6), (1, 0), regression="linear")
        graph = wn.FixedGraph((("a", "b"), ("a", "c")), directed=True)
        network = wn.Network(graph, loss_curve=curve, burst_loss=wn.BurstLoss(0, 0, 0, 1))
        agents = (wn.AgentState("a", 1, 1), wn.AgentState("b", 2, 1), wn.AgentState("c", 7, 1))
        sc = scenario(network, agents=agents)

        def send(agent_id, rng):
            return lambda obs: wn.Action(broadcast="test" if obs.step == 0 else None)

        results = wn.Experiment(sc, {"send": send}).run(replay=True)
        self.assertEqual(results.replays[0].snapshots[2].delivered, (("a", "b", 0),))
        self.assertEqual(results.trials[0].sent_bytes, 8)
        self.assertEqual(results.trials[0].received_bytes, 4)
        self.assertEqual(wn.Network.from_dict(network.to_dict()), network)

    def test_burst_state_pairs_even_when_one_policy_sends_less_often(self):
        def factory(every):
            def build(agent_id, rng):
                return lambda obs: wn.Action(broadcast="x" if agent_id == "a" and obs.step % every == 0 else None)
            return build

        link = wn.Network(wn.Complete(), loss=0.15, burst_loss=wn.BurstLoss(0.3, 0.4, 0.1, 0.9))
        sc = scenario(link, steps=100)
        results = wn.Experiment(sc, {"always": factory(1), "even": factory(2)}, seed=8).run(replay=True)
        always, even = ({step for frame in replay.snapshots for _, _, step in frame.delivered}
                        for replay in results.replays)
        self.assertEqual(even, {step for step in always if step % 2 == 0})
        self.assertGreater(len(even), 0)
        self.assertLess(len(even), 50)

    @staticmethod
    def _legacy_csv(path: Path) -> bytes:
        with path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            appended = {"sent_bytes", "received_bytes", "dropped_bandwidth_count"}
            buffer = StringIO(newline="")
            writer = csv.DictWriter(buffer, fieldnames=[name for name in reader.fieldnames if name not in appended],
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(reader)
        return buffer.getvalue().encode("utf-8")

    def test_seeded_default_run_preserves_original_trial_columns(self):
        def idle(agent_id, rng):
            return lambda observation: wn.Action()

        def walk(agent_id, rng):
            return lambda observation: wn.Action(speed=1, broadcast="hello")

        sc = wn.Scenario(wn.World(20, 20), (wn.AgentState("a", 1, 3), wn.AgentState("b", 1, 4)),
                         (wn.RescueObject("subject", 4, 3),), sensor=wn.DetectionSensor(2, probability=0.8), steps=6,
                         communication=wn.Network(wn.Complete(), delay_steps=1, loss=0.35),
                         neighbor_topology=wn.DelaunayGraph())
        results = wn.Experiment(sc, {"idle": idle, "walk": walk}, seed=14).run(4)
        with TemporaryDirectory() as directory:
            legacy = self._legacy_csv(results.export(directory) / "trials.csv")
        self.assertEqual(sha256(legacy).hexdigest(), "dac9e5fbf3e004247c482c6e3360046451755bb4e45ca567bf937ff5f727fc06")
