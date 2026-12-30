"""Regression tests for world-level interaction laws and dynamic membership."""
from dataclasses import replace
import math
import importlib.util
from tempfile import TemporaryDirectory
import unittest

import waspnest as wn


def idle(agent_id, rng):
    return lambda observation: wn.Action(scan=False)


def deactivate_second(first, second, context):
    second.delete()


def random_push(first, second, context):
    first.push(context.rng.uniform(-1, 1), 0)
    second.push(context.rng.uniform(-1, 1), 0)


def scenario(**kwargs):
    settings = dict(world=wn.World(20, 20), agents=(wn.AgentState('a', 5, 5), wn.AgentState('b', 7, 5)),
                    steps=4, stop_on_all_found=False)
    settings.update(kwargs)
    return wn.Scenario(**settings)


class InteractionTests(unittest.TestCase):
    def test_radial_law_world_boundaries_and_serialization(self):
        law = wn.RadialInteraction(radius_m=4, strength_mps=-2)
        config = scenario(interactions=(law,))
        frame = wn.Simulation(config, idle).step()
        self.assertEqual([a.x for a in frame.agents], [4, 8])
        self.assertEqual(wn.Scenario.from_dict(config.to_dict()), config)
        spatial = wn.Scenario(wn.World3D(20, 20, 20),
                    (wn.AgentState('a', 5, 5, z=2), wn.AgentState('b', 5, 5, z=4)),
                    interactions=(law,))
        self.assertEqual([a.z for a in wn.Simulation(spatial, idle).step().agents], [1, 5])
        bounded = scenario(world=wn.World(20, 20, obstacles=(wn.RectangleObstacle(2, 0, 4.5, 10),)),
                           interactions=(law,))
        self.assertAlmostEqual(wn.Simulation(bounded, idle).step().agents[0].x, 4.5)

    def test_simultaneous_displacements_and_handle_expiry(self):
        seen = []
        def law(first, second, context):
            seen.append((first, first.x, second.x))
            first.displace(1, 0)
            second.displace(-1, 0)
        config = scenario(agents=(wn.AgentState('c', 9, 5), wn.AgentState('b', 7, 5), wn.AgentState('a', 5, 5)),
                          interactions=(wn.InteractionLaw(law),))
        frame = wn.Simulation(config, idle).step()
        self.assertEqual([(x, y) for _, x, y in seen], [(5, 7), (5, 9), (7, 9)])
        self.assertEqual([a.x for a in frame.agents], [7, 7, 7])
        with self.assertRaises(RuntimeError):
            seen[0][0].delete()

    def test_swept_interaction_can_detect_crossing(self):
        def cross(agent_id, rng):
            return lambda obs: wn.Action(speed=4, heading=0 if agent_id=='a' else math.pi, scan=False)
        config = scenario(agents=(wn.AgentState('a', 4, 5), wn.AgentState('b', 8, 5, math.pi)),
                          interactions=(wn.InteractionLaw(deactivate_second, radius_m=.1, swept=True),))
        frame = wn.Simulation(config, cross).step()
        self.assertEqual(frame.deleted_agents, ('b',))
        endpoint = replace(config, interactions=(wn.InteractionLaw(deactivate_second, radius_m=.1),))
        self.assertEqual(wn.Simulation(endpoint, cross).step().deleted_agents, ())

    def test_delete_prunes_fixed_graph_and_inflight_messages(self):
        history = []
        def talk(agent_id, rng):
            def policy(obs):
                history.append((agent_id, obs.step, tuple(n.id for n in obs.neighbors), len(obs.inbox)))
                return wn.Action(scan=False, broadcast='hi', recipient_ids=('b',) if agent_id=='a' else ('a',))
            return policy
        fixed = wn.FixedGraph((('a', 'b'),))
        config = scenario(communication=wn.Network(fixed, delay_steps=1), neighbor_topology=fixed,
                          interactions=(wn.InteractionLaw(deactivate_second, 3),))
        sim = wn.Simulation(config, talk)
        first = sim.step()
        self.assertEqual(first.deleted_agents, ('b',))
        self.assertEqual(tuple(a.id for a in first.agents), ('a',))
        self.assertEqual(len(first.attempts), 2)  # still sent during the completed tick
        sim.step(); sim.step()
        self.assertEqual(history, [('a',0,('b',),0), ('b',0,('a',),0), ('a',1,(),0), ('a',2,(),0)])
        self.assertEqual(sim.received_count, 0)
        self.assertEqual(set(sim.scan_ticks), {'a','b'})

    def test_external_action_deletion_empty_population_and_reset(self):
        sim = wn.Simulation(scenario(), idle)
        a = sim.agent('a')
        a.delete(); a.delete()
        self.assertEqual(sim.step().deleted_agents, ('a',))
        a.delete()  # idempotent
        sim.agent('b').delete()
        self.assertEqual(sim.step().deleted_agents, ('b',))
        self.assertEqual(sim.termination, 'no_agents')
        sim.reset()
        self.assertEqual(len(sim.agents), 2)
        with self.assertRaises(RuntimeError): a.delete()
        def self_delete(agent_id, rng): return lambda obs: wn.Action(delete=True, scan=False)
        results = wn.Experiment(scenario(), {'exit': self_delete}, metrics={'pose': wn.pose_error()}).run(replay=True)
        final = results.replays[0].snapshots[-1]
        self.assertFalse(final.agents)
        self.assertEqual(final.deleted_agents, ('a','b'))
        self.assertIsNone(results.trials[0].metrics['pose'])
        with TemporaryDirectory() as directory:
            restored = wn.Results.load(results.export(directory))
        self.assertEqual(restored.replays, results.replays)

    def test_delayed_neighbors_do_not_resurrect_deleted_agents(self):
        observations = []
        def observe(agent_id, rng):
            def policy(obs):
                observations.append((obs.step, agent_id, tuple(n.id for n in obs.relative_neighbors)))
                return wn.Action(scan=False)
            return policy
        config = scenario(neighbor_topology=wn.FixedGraph((('a','b'),)), neighbor_mode='relative',
                          neighbor_delay_steps=2, interactions=(wn.InteractionLaw(deactivate_second, 3),))
        sim = wn.Simulation(config, observe)
        for _ in range(4): sim.step()
        self.assertTrue(all(not neighbors for _,_,neighbors in observations))
        self.assertFalse(any(agent=='b' and step>0 for step,agent,_ in observations))

    def test_custom_loader_and_seed_isolation(self):
        config = scenario(interactions=(wn.InteractionLaw(random_push, 10, 'random'),))
        with self.assertRaisesRegex(ValueError, 'interaction_loader'):
            wn.Scenario.from_dict(config.to_dict())
        loaded = wn.Scenario.from_dict(config.to_dict(), interaction_loader=lambda spec: wn.InteractionLaw(
            random_push, spec['radius_m'], spec['name'], spec['swept']))
        self.assertEqual(config, loaded)
        experiment = wn.Experiment(config, {'idle': idle}, seed=7)
        serial = experiment.run(3, replay=True)
        thread = experiment.run(3, replay=True, workers=2, backend='thread')
        process = experiment.run(3, replay=True, workers=2, backend='process')
        self.assertEqual(serial.replays, thread.replays)
        self.assertEqual(serial.replays, process.replays)
        self.assertEqual(serial.trials, process.trials)

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "Matplotlib optional")
    def test_replay_hides_removed_agents_in_both_dimensions(self):
        import matplotlib.pyplot as plt
        from waspnest.viewer import ReplayViewer
        plt.switch_backend('Agg')
        for spatial in (False, True):
            config = scenario(interactions=(wn.InteractionLaw(deactivate_second, 3),))
            if spatial:
                config = replace(config, world=wn.World3D(20,20,20),
                                 agents=tuple(replace(a,z=2) for a in config.agents))
            results = wn.Experiment(config, {'idle': idle}).run(replay=True)
            viewer = ReplayViewer(results)
            try:
                marker = viewer._scene._agents['b']
                viewer.seek(0)
                self.assertEqual(len(marker.get_xdata()), 1)
                viewer.seek(1)
                values = marker.get_data_3d() if spatial else marker.get_data()
                self.assertTrue(all(len(axis)==0 for axis in values))
                viewer.seek(0)
                values = marker.get_data_3d() if spatial else marker.get_data()
                self.assertTrue(all(len(axis)==1 for axis in values))
            finally:
                plt.close(viewer.figure)

    def test_invalid_displacement(self):
        def bad(first, second, context): first.displace(1,2,3)
        with self.assertRaisesRegex(ValueError, '2 components'):
            wn.Simulation(scenario(interactions=(wn.InteractionLaw(bad),)), idle).step()


if __name__ == '__main__':
    unittest.main()
