# WaspNest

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
