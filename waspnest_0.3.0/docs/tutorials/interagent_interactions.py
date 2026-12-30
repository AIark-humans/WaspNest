"""World-level pairwise interactions and deletion, independent of policies."""
from waspnest import Action, AgentState, InteractionLaw, RadialInteraction, Replay, Scenario, Simulation, World
from waspnest.viewer import ReplayViewer


def idle(agent_id, rng):
    # This policy does not know which other agents exist.
    def act(observation):
        return Action(scan=False)
    return act


def absorb(first, second, context):
    # The interaction engine checks pairs within the specified radius.
    # This abstract example models a collector absorbing a token.
    if first.id == 'collector' and second.id.startswith('token'):
        second.delete()
    elif second.id == 'collector' and first.id.startswith('token'):
        first.delete()


def main():
    world = World(20, 12)
    agents = (
        AgentState('collector', 10, 6),
        AgentState('token-1', 8, 6),
        AgentState('token-2', 12, 6),
        AgentState('token-3', 10, 9),
    )
    interactions = (
        # Attraction acts on each pair without requiring a policy to command it.
        RadialInteraction(radius_m=6, strength_mps=0.7),
        InteractionLaw(absorb, radius_m=0.6, name='collect'),
    )
    scenario = Scenario(world, agents, dt=0.2, steps=100, interactions=interactions)
    simulation = Simulation(scenario, idle, seed=5)
    snapshots = [simulation.snapshot]
    while simulation.termination is None:
        snapshot = simulation.step()
        snapshots.append(snapshot)
        if snapshot.deleted_agents:
            print(f'Time {snapshot.time_s:.1f}s | removed: {snapshot.deleted_agents}')
    print('Survivors:', [agent.id for agent in simulation.agents])
    viewer = ReplayViewer(Replay('Pairwise interactions', 0, tuple(snapshots)), world=world)
    viewer.show()


if __name__ == '__main__':
    main()
