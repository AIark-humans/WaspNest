import math
import unittest
from dataclasses import replace

import waspnest as wn


def relative_scenario(*, spatial=False, **options):
    settings = dict(steps=4, stop_on_all_found=False, neighbor_mode="relative", neighbor_topology=wn.Complete())
    settings.update(options)
    if spatial:
        world = wn.World3D(20, 20, 20)
        agents = (wn.AgentState("a", 5, 4, heading=0.8, z=6, pitch=-0.4),
                  wn.AgentState("b", 11, 7, heading=-0.3, z=9, pitch=0.1))
    else:
        world = wn.World(20, 20)
        agents = (wn.AgentState("a", 5, 4, heading=0.8), wn.AgentState("b", 11, 7))
    return wn.Scenario(world, agents, **settings)


def watch(scenario, actions=lambda agent_id: wn.Action()):
    observations = {agent.id: [] for agent in scenario.agents}

    def policy(agent_id, rng):
        def act(observation):
            observations[agent_id].append(observation)
            return actions(agent_id)
        return act

    simulation = wn.Simulation(scenario, policy, seed=11)
    while simulation.termination is None:
        simulation.step()
    return observations


def reconstruct(observer, measurement):
    azimuth = measurement.bearing_rad
    if observer.z is None:
        angle = azimuth + observer.heading
        return (observer.x + measurement.range_m * math.cos(angle),
                observer.y + measurement.range_m * math.sin(angle))

    # Undo body pitch, then body yaw, and translate into the world frame.
    elevation = measurement.elevation_rad
    x = measurement.range_m * math.cos(elevation) * math.cos(azimuth)
    y = measurement.range_m * math.cos(elevation) * math.sin(azimuth)
    z = measurement.range_m * math.sin(elevation)
    horizontal = x * math.cos(observer.pitch) - z * math.sin(observer.pitch)
    return (observer.x + horizontal * math.cos(observer.heading) - y * math.sin(observer.heading),
            observer.y + horizontal * math.sin(observer.heading) + y * math.cos(observer.heading),
            observer.z + x * math.sin(observer.pitch) + z * math.cos(observer.pitch))


class RelativeNeighborTests(unittest.TestCase):
    def test_relative_measurement_reconstructs_true_peer_in_2d_and_3d(self):
        for spatial in (False, True):
            with self.subTest(spatial=spatial):
                scenario = relative_scenario(spatial=spatial, neighbor_range_noise=wn.RelativeNoise())
                for obs in watch(scenario)["a"]:
                    self.assertEqual(obs.neighbors, ())
                    measurement, = obs.relative_neighbors
                    self.assertEqual(measurement.id, "b")
                    self.assertEqual(measurement.elevation_rad is not None, spatial)
                    target = (11, 7, 9) if spatial else (11, 7)
                    self.assertLess(math.dist(reconstruct(obs.self_state, measurement), target), 1e-9)

    def test_only_observer_drift_affects_world_reconstruction(self):
        drift = wn.PoseDrift(position_rw_m_per_sqrt_s=0.5)
        own = watch(relative_scenario(profiles=(wn.AgentProfile("a", pose_drift=drift),)))["a"][-1]
        peer = watch(relative_scenario(profiles=(wn.AgentProfile("b", pose_drift=drift),)))["a"][-1]
        self.assertEqual(own.relative_neighbors, peer.relative_neighbors)
        self.assertGreater(math.dist(reconstruct(own.self_state, own.relative_neighbors[0]), (11, 7)), 0.1)
        self.assertLess(math.dist(reconstruct(peer.self_state, peer.relative_neighbors[0]), (11, 7)), 1e-9)

    def test_delayed_sample_uses_earlier_range_and_body_frame(self):
        scenario = relative_scenario(neighbor_delay_steps=2, neighbor_radius_m=7.0)

        def move(agent_id):
            return wn.Action(speed=1, heading=math.pi if agent_id == "a" else 0)

        views = watch(scenario, move)["a"]
        self.assertEqual([obs.relative_neighbors for obs in views[:2]], [(), ()])
        sample, = views[2].relative_neighbors
        self.assertLess(math.dist(reconstruct(scenario.agents[0], sample), (11, 7)), 1e-9)
        self.assertEqual(views[3].relative_neighbors, ())
        self.assertEqual(wn.Scenario.from_dict(scenario.to_dict()), scenario)

    def test_dropout_and_noise_pair_across_policies(self):
        scenario = relative_scenario(steps=20, neighbor_dropout=0.5,
                                     neighbor_range_noise=wn.RelativeNoise(0.2, 0.03, 0.04))
        recordings = {name: [] for name in ("quiet", "scan")}

        def factory(name):
            def build(agent_id, rng):
                def act(obs):
                    recordings[name].append(obs.relative_neighbors)
                    return wn.Action(scan=name == "scan", broadcast="test" if name == "scan" else None)
                return act
            return build

        scenario = replace(scenario, communication=wn.Network(wn.Complete(), loss=0.5))
        experiment = wn.Experiment(scenario, {name: factory(name) for name in recordings}, seed=9)
        paired = experiment.run(2, replay=True)
        self.assertEqual(recordings["quiet"], recordings["scan"])
        self.assertTrue(any(recordings["quiet"]))
        self.assertTrue(any(not samples for samples in recordings["quiet"]))
        baseline = tuple(recordings["scan"])
        recordings["scan"].clear()
        alone = wn.Experiment(scenario, {"scan": factory("scan")}, seed=9).run(2, replay=True)
        self.assertEqual(tuple(recordings["scan"]), baseline)
        self.assertEqual(tuple(t for t in paired.trials if t.policy == "scan"), alone.trials)
        self.assertEqual(tuple(r for r in paired.replays if r.policy == "scan"), alone.replays)
        dropped = watch(replace(scenario, neighbor_dropout=1.0))
        self.assertTrue(all(not obs.relative_neighbors and not obs.neighbors
                            for views in dropped.values() for obs in views))

    def test_absolute_mode_and_legacy_scenario_defaults(self):
        scenario = replace(relative_scenario(), neighbor_mode="absolute")
        legacy = scenario.to_dict()
        for key in ("neighbor_mode", "neighbor_range_noise", "neighbor_dropout", "neighbor_delay_steps",
                    "min_separation_m"):
            del legacy[key]
        decoded = wn.Scenario.from_dict(legacy)
        self.assertEqual(scenario, decoded)
        obs = watch(decoded)["a"][0]
        self.assertEqual(obs.neighbors, (decoded.agents[1],))
        self.assertEqual(obs.relative_neighbors, ())
