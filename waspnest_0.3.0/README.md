# WaspNest

This directory contains WaspNest `0.3.0`.

WaspNest runs reproducible 2D and 3D multi-agent sensing experiments. Define a
world, agents, objects, and policies, then compare policies across matched trials
and inspect recorded runs with the replay viewer.

**Documentation and paper reconstructions:** [waspnest.vercel.app](https://waspnest.vercel.app/).

## Installation

WaspNest requires Python 3.10 or newer. Install from PyPI:

```sh
python -m pip install waspnest
```

The core simulator uses only the Python standard library. For Delaunay meshes
and the optional desktop replay viewer, install the extras:

```sh
python -m pip install "waspnest[mesh,viewer]"
waspnest-viewer --demo 3d
```

## Quickstart

Compare two simple policies on matched trials, save the run, and inspect the
results. Distances are in metres, time in seconds, and angles in radians.

```python
from waspnest import Action, AgentState, Experiment, RescueObject, Scenario, World, summarize


def walk(agent_id, rng):
    return lambda observation: Action(speed=2, heading=0)


def idle(agent_id, rng):
    return lambda observation: Action(speed=0)


scenario = Scenario(
    world=World(30, 20),
    agents=(AgentState("searcher", 2, 3),),
    objects=(RescueObject("subject", 16, 3),),
    steps=6,
)
results = Experiment(scenario, {"walk": walk, "idle": idle}, seed=7).run(3, replay=True)
print(summarize(results))
results.export("example-results")  # Use a new or empty directory.
```

With the viewer extra installed, replay the recorded run:

```sh
waspnest-viewer example-results --policy walk --trial 0
```

Use `World3D(width, height, depth)` and absolute `z` coordinates for spatial
experiments. Policies, experiment execution, and export use the same API.

### Parallel experiments (0.3.0)

In a script, call `experiment.run(300, workers=8)` to distribute independent
trial seeds across workers. Every policy for a given seed stays together, and
results are returned in their original deterministic order. Use `workers=None`
for automatic CPU-based sizing. Automatic mode prefers separate processes for
CPU-heavy work; use `backend="thread"` for interactive sessions or thread-safe
callbacks that cannot be serialized. Put process-based calls under the
`if __name__ == "__main__":` guard. See the [parallel trials tutorial](docs/tutorials/07-parallel-trials.md)
for a complete working example, callback isolation rules and a timing benchmark.

### Scalar fields and automatic superposition

Create spatial maps independently using `ScalarField`, or attach a sequence
of fields to a 2D `Scenario(fields=(first, second))`. The simulator reports
overlapping pairs, automatically superimposes their values, and exposes the
result as `Simulation.combined_field` and local `Observation.field_value`.
Researchers may override the incoming field's `superimpose()` method to
define a custom interaction.
See the [beginner tutorial](docs/tutorials/05-scalar-fields.md) and
[API reference](docs/scalar_fields.md). This feature is not in the
published 0.2.0 distribution.

## Research scope

WaspNest models kinematic agents, configurable sensing and noise, communication
topologies and channel effects, and paired experiment evaluation. It is not a
flight-dynamics, rigid-body contact, or hardware-certification simulator.
Published validation cases identify the wheel version, assumptions, and the
extent of the reproduction; they do not establish universal model accuracy.

## Develop from source

Run these commands from the directory containing `pyproject.toml`. WaspNest
requires Python 3.10 or newer.

```powershell
python -m pip install .
```

```powershell
python -m pip install -e ".[dev]"
python -m pytest waspnest/tests -q
python -m pip install build twine
python -m build --outdir dist/pypi
python -m twine check --strict dist/pypi/*
```

The source tree includes `DEVELOPMENT.md`, `RELEASING.md`, `waspnest/CHANGES.md`,
and `docs/validation.md`. Install `.[benchmarks]` for the additional numerical
dependencies used by the research scripts. Historical development wheels are
not part of the public release upload.

### Inter-agent dynamics

Define world-level pairwise `InteractionLaw` callbacks or use `RadialInteraction` for attraction/repulsion. An interaction handle supports `agent.delete()`, `agent.displace(...)` and `agent.push(...)`; removed agents are recorded in replay snapshots. See [the inter-agent tutorial](docs/tutorials/08-interagent-interactions.md).
