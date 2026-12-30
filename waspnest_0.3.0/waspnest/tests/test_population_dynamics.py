"""Regression tests for dynamic births and true neighborhood laws."""
from tempfile import TemporaryDirectory
from dataclasses import replace
import unittest
import waspnest as wn


def idle(agent_id, rng):
    return lambda obs: wn.Action(scan=False)


def majority(agent, neighbors, context):
    team = agent.id[0]
    friends = 1 + sum(n.id.startswith(team) for n in neighbors)
    rivals = sum(not n.id.startswith(team) for n in neighbors)
    if rivals > friends:
        agent.delete()


class PopulationTests(unittest.TestCase):
    def test_majority_is_simultaneous_and_records_final_pose(self):
        agents = (wn.AgentState('a1',4,4), wn.AgentState('b1',5,4), wn.AgentState('b2',4,5))
        law = wn.NeighborhoodInteraction(majority,2,'majority')
        scenario = wn.Scenario(wn.World(10,10),agents,interactions=(law,),steps=2)
        sim = wn.Simulation(scenario,idle)
        frame = sim.step()
        self.assertEqual(frame.deleted_agents,('a1',))
        self.assertEqual(frame.removed_agent_states,(agents[0],))
        self.assertEqual(tuple(a.id for a in frame.agents),('b1','b2'))
        loaded = wn.Scenario.from_dict(scenario.to_dict(), interaction_loader=lambda spec: wn.NeighborhoodInteraction(majority,spec['radius_m'],spec['name']))
        self.assertEqual(loaded,scenario)
        with TemporaryDirectory() as directory:
            results = wn.Experiment(scenario,{'idle':idle}).run(replay=True)
            self.assertEqual(wn.Results.load(results.export(directory)).replays,results.replays)

    def test_spawn_initializes_policy_sensing_network_and_unique_id(self):
        seen=[]
        def factory(agent_id,rng):
            def act(obs):
                seen.append((agent_id,obs.step,tuple(n.id for n in obs.neighbors)))
                return wn.Action(scan=True,broadcast='hi')
            return act
        scenario=wn.Scenario(wn.World(10,10),(wn.AgentState('a',2,2),),steps=4,
                            stop_on_all_found=False,neighbor_topology=wn.Complete(),communication=wn.Network(wn.Complete()))
        sim=wn.Simulation(scenario,factory)
        sim.step()
        new=wn.AgentState('b',3,2)
        sim.spawn_agent(new)
        with self.assertRaises(ValueError): sim.spawn_agent(new)
        frame=sim.step()
        self.assertEqual(frame.spawned_agents,('b',))
        self.assertEqual(frame.scanning,('a','b'))
        self.assertEqual(frame.attempts,(('a','b'),('b','a')))
        self.assertIn(('b',1,('a',)),seen)
        sim.agent('b').delete()
        self.assertEqual(sim.step().removed_agent_states,(new,))
        self.assertEqual(sim.scan_ticks['b'],1)
        with self.assertRaises(ValueError): sim.spawn_agent(new)
        sim.reset(); sim.spawn_agent(new); self.assertEqual(sim.step().spawned_agents,('b',))

    def test_newborn_does_not_appear_in_old_neighbor_samples(self):
        seen=[]
        def factory(agent_id,rng):
            def act(obs):
                seen.append((agent_id,obs.step,tuple(n.id for n in obs.relative_neighbors)))
                return wn.Action(scan=False)
            return act
        scenario=wn.Scenario(wn.World(10,10),(wn.AgentState('a',2,2),),steps=5,
                            neighbor_topology=wn.Complete(),neighbor_mode='relative',neighbor_delay_steps=2)
        sim=wn.Simulation(scenario,factory)
        sim.step();sim.spawn_agent(wn.AgentState('b',3,2));sim.step();sim.step();sim.step()
        self.assertIn(('a',2,()),seen)
        self.assertIn(('b',2,()),seen)
        self.assertIn(('a',3,('b',)),seen)
        self.assertIn(('b',3,('a',)),seen)

    def test_validate_spawn_geometry(self):
        scenario=wn.Scenario(wn.World(10,10),(wn.AgentState('a',2,2),),steps=2)
        sim=wn.Simulation(scenario,idle)
        with self.assertRaises(ValueError): sim.spawn_agent(wn.AgentState('b',12,2))
        with self.assertRaises(ValueError): sim.spawn_agent(wn.AgentState('b',2,2,z=3))
        with self.assertRaises(ValueError): sim.spawn_agent(wn.AgentState('a',2,2))

if __name__ == '__main__': unittest.main()
