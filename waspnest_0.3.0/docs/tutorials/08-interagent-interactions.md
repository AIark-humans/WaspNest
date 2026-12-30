# 08. Inter-agent interaction laws

A policy decides what an individual agent commands. An interaction law describes a rule of the simulated world that applies to pairs: attraction, repulsion, contact, absorption, or other model-specific behavior. These mechanisms are independent from the communication and observation graphs.

## 1. Add a built-in law

```python
from waspnest import AgentState, World, Scenario, RadialInteraction

scenario = Scenario(
    world=World(20, 20),
    agents=(AgentState('a', 5, 5), AgentState('b', 7, 5)),
    interactions=(RadialInteraction(radius_m=4, strength_mps=-2),),
)
```

Positive strength attracts; negative strength repels. The magnitude declines linearly with separation until the radius is reached. This is a kinematic displacement law, not a mass/acceleration/force integrator. World bounds and obstacles limit resulting displacements.

## 2. Write your own law

```python
from waspnest import InteractionLaw


def absorb(first, second, context):
    if first.id == 'collector' and second.id.startswith('token'):
        second.delete()
    elif second.id == 'collector' and first.id.startswith('token'):
        first.delete()


law = InteractionLaw(absorb, radius_m=0.5, name='absorb')
```

Each unordered pair is evaluated once per tick, in sorted ID order. `radius_m` filters interactions independently of communication range and neighbor visibility. Omit the radius to check all pairs. Set `swept=True` to check closest approach along the ordinary resolved movement paths, rather than just endpoint distance; this helps detect fast-moving agents crossing during a tick. The initial implementation uses all-pairs enumeration, so the worst-case pair count is quadratic in population size.

The callback receives `InteractionAgent` handles and an `InteractionContext`:

| API | Meaning |
|---|---|
| `agent.id`, `agent.x`, `agent.y`, `agent.z` | True resolved pose |
| `agent.position`, `agent.state`, `agent.previous_state` | Immutable geometry and previous pose |
| `agent.displace(dx, dy[, dz])` | Request displacement in metres |
| `agent.push(vx, vy[, vz])` | Request per-tick displacement equal to velocity times dt |
| `agent.delete()` | Request removal at the completed tick boundary |
| `context.distance_m`, `context.closest_distance_m` | Endpoint and swept separation |
| `context.dt`, `context.step`, `context.time_s` | Tick duration, zero-based tick and tick-end time |
| `context.rng` | Independent deterministic RNG for this law, pair, and tick |

## 3. Remove agents from other contexts

In an interaction callback, call `first.delete()` or `second.delete()`. In a policy, return `Action(delete=True, scan=False)` to remove the policy's own agent. From outside the simulation, use `simulation.agent('a').delete()` or `simulation.delete_agent('a')` to request removal before the next tick.

The law's deletion and self-deletion requests take effect at tick end. Completed-tick communications, scans, and reports are retained as historical events; a removed agent is absent from the tick-end population and future policy calls, neighbor samples, motion, sensing, and networking. Undelivered messages involving removed agents are discarded. Custom topologies must accept a changing population, as built-in topologies do. Requests are idempotent. `snapshot.deleted_agents` records removed IDs. If no agents remain, the simulation ends with `termination='no_agents'` unless the mission specifies another stop reason. Reset restores the original population and invalidates old external handles.

## 4. Simultaneous effects and reproducible experiments

Tick order: policy commands, normal movement, pairwise interactions on a common immutable set of proposed poses, sum requested displacements and resolve world constraints, optional minimum separation, completed-tick events, deletion, snapshot.

All pair callbacks see the same positions before any interaction displacement. Multiple requests for an agent are summed using `math.fsum`. Deletion does not interrupt later pair evaluation during that tick. Do not mutate snapshots or retain interaction handles after the phase. Callbacks can keep model-specific state in a callable object copied per trial; avoid mutable global variables or closure captures, especially with parallel workers.

Built-in laws round-trip through `Scenario.to_dict()` / `Scenario.from_dict()`. Custom callbacks are not serialized as executable code: their metadata is recorded in the manifest, and reconstructing them requires `interaction_loader`. For process workers, use a picklable callback (e.g. a top-level function).

## 5. Run the interactive example

From the WaspNest 0.3.0 source directory:

```bash
python -m docs.tutorials.interagent_interactions
```

The example uses an attraction law to bring abstract particles together, then an absorption law removes tokens when they reach a collector. No policy has to manage physical interactions or manually delete replay markers.


## 6. Population dynamics and whole neighborhoods

`NeighborhoodInteraction` evaluates one focal agent with all other live agents within a radius. Use it for rules depending on the local population, rather than attempting to infer a majority across independent pair callbacks.

```python
from waspnest import NeighborhoodInteraction


def outnumbered(agent, nearby, context):
    faction = agent.id.split('-')[0]
    friendly = 1 + sum(peer.id.startswith(faction + '-') for peer in nearby)
    enemy = len(nearby) - (friendly - 1)
    if enemy > friendly:
        agent.delete()


law = NeighborhoodInteraction(outnumbered, radius_m=7.2, name='local majority')
```

Every decision uses the same live population and resolved position sample, so ties are safe and deletion order cannot change another agent's counts. `nearby` excludes the focal agent. The focal agent counts as friendly in this example.

To add a new agent to a live run, call `simulation.spawn_agent(AgentState('new-id', 5, 5))`. It appears at the next tick start with scenario-default parameters and its own seeded policy, sensor, and communication state. IDs are unique per trial and cannot be reused, even after removal. Reset restores the original population. `Snapshot.spawned_agents` and `Snapshot.removed_agent_states` record births and exact terminal poses for custom replay overlays. Spawning is available only before termination. The built-in viewer shows live agents; a demo may use terminal poses to display persistent inactive markers.

See `demos/colony_game_demo.py` for a renewable-resource example with competing insect colonies, local numerical superiority, births funded by delivered resources, and inactive-agent recovery.
