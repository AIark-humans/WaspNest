# WaspNest: Adaptive Sensing and Communication

Implemented in **WaspNest 0.2.0.dev7**. The earlier dev6 release remains
unchanged. These capabilities support adaptive decentralized sensing and
radio protocols such as Cortés et al., [Coverage Control for Mobile Sensing
Networks](https://arxiv.org/abs/math/0212212), Section IV.

## Public API

| Field | Meaning |
|---|---|
| `Scenario.neighbor_radius_m` | Initial observation radius for all agents; `None` is unbounded. |
| `AgentProfile.neighbor_radius_m` | Optional initial finite radius for one agent. |
| `Action.neighbor_radius_m` | Set the agent's radius, starting next tick. `None` leaves its current setting alone. |
| `Action.reset_neighbor_radius` | Restore the initial profile or scenario radius, including unbounded. |
| `Observation.neighbor_radius_m` | Currently configured observation radius. |
| `Observation.neighbor_sample_step`, `neighbor_sample_radius_m` | Tick and radius used by the returned neighbor sample; may differ from the current setting when delayed. A missing sample step means no sample was available. |
| `Action.broadcast_radius_m` | Finite range for this message only; otherwise use the network's configured radius. |
| `Action.recipient_ids` | One ID or collection of IDs; omitted means broadcast. Duplicates are collapsed and ordering is deterministic. An empty collection targets nobody. |
| `Action.request_id` | Optional nonempty correlation ID, preserved in delivered messages. |
| `Message.radius_m`, `recipient_ids`, `request_id` | Effective send range, requested audience, and correlation ID. |

All finite radii are nonnegative metres, including zero. Distances use true
pre-move 2D/3D positions and the closed boundary. A radius override replaces
the scenario or network default, rather than being capped by it. A
`LocalDelaunay` or other topology still enforces its own edge constraints.
Sensing retains its existing FOV, occlusion, noise, dropout and delay settings.
Use `Complete()` when every peer within the specified radius should be eligible.

```python
from waspnest import Action, AgentState, Complete, Network, Scenario, World

scenario = Scenario(
    World(100, 100),
    agents=(AgentState("a", 10, 10), AgentState("b", 24, 10)),
    neighbor_topology=Complete(),
    neighbor_radius_m=5,
    communication=Network(Complete(), radius_m=5),
    stop_on_all_found=False,
)

# The sensing radius takes effect next tick; this radio message uses 20 m now.
action = Action(
    neighbor_radius_m=15,
    broadcast="request_position",
    broadcast_radius_m=20,
    request_id="a:0",
)
```

An illustrative reply policy (position data encoded as JSON in the existing
text payload):

```python
import json
import math
from waspnest import Action

def policy(agent_id, rng):
    def act(obs):
        for message in obs.inbox:
            if message.text == "request_position":
                return Action(
                    scan=False,
                    broadcast=json.dumps([obs.self_state.x, obs.self_state.y]),
                    broadcast_radius_m=20,
                    recipient_ids=message.sender,
                    request_id=message.request_id,
                )
        return Action(scan=False)
    return act
```

In a real protocol, select the reply radius using the requester's advertised
position, movement bound or known channel range. A policy may make at most
one outgoing transmission per tick, as before. Queue multiple replies in
policy-local state. Targeted messages traverse the same channel as broadcasts:
a recipient must pass the topology and range checks, then bandwidth, packet
loss and delay. The existing UTF-8 payload byte accounting is unchanged;
radius, target and correlation metadata do not count as wire payload bytes.
No communication topology is created implicitly.

## Replay and export

Use `Experiment(...).run(replay=True).export("results")` to retain the following
in each `replay.jsonl` row:

- `neighbor_radii`: agent ID and radius effective for the next observation.
- `transmissions`: one message record per outgoing payload, even if no
  eligible recipients exist.
- `attempts`: the existing sender/recipient rows, including bandwidth and
  loss rejections; `delivered` retains its original triples.
- `delivered_messages`: recipient ID and original message metadata for each
  delivered payload.

`Results.load` restores these values, and loads legacy exports without them
using empty tuples. Trial CSV totals remain unchanged in schema. Adaptive
settings reset between trials. The viewer can still play both old and new
replays; the added metadata is available in the replay data.

## Section IV validation

The [adaptive protocol benchmark](cortes_adaptive_protocols.py) reconstructs
the communication and sensing algorithms using genuine finite-range WaspNest
observations and request/reply messages. Voronoi half-plane clipping and
uniform-density moments belong to the policies and evaluator, not the
simulator. The test uses a unit square, four agents, local staggered control
schedules and exact polygon moments. See the validation page for results.

```powershell
python docs/cortes_adaptive_protocols.py --wheel dist/waspnest-0.2.0.dev7-py3-none-any.whl --initial-radius .15 --output build/cortes-adaptive-dev7.json
```

Section IV specifies algorithms and convergence propositions, not numerical
trajectory datasets. This is a numerical reconstruction, not an exact
replication of author traces or a convergence proof. It uses a conservative
full-domain radius certificate, tick-based expansion, one-tick reliable
delivery, and a bounded reply collection window during which requesters
remain stationary. These are documented discretization choices.

## Status

- [x] Persistent per-agent radius and observation metadata.
- [x] Per-transmission radio radius, directed recipients and request IDs.
- [x] Legacy behavior and channel constraints retained.
- [x] Replay/experiment export and backward-compatible loading.
- [x] Dedicated regression tests and package-level validation.
- [x] Section IV protocol reconstructions against the updated wheel.
