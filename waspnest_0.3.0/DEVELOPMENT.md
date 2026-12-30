# WaspNest developer guide

## Set up your IDE

Open the directory containing `pyproject.toml` and `waspnest/` and select a Python 3.10 or newer interpreter. Use that directory as the working directory for your terminal and debugger. Save example scripts alongside `waspnest/` so the interpreter can import the local package.

The basic simulator uses the standard library. The `dev` extra installs the test runner and the optional dependencies used by the viewer and mesh tests. See the [package README](README.md) for local builds.

```powershell
python -m pip install -e ".[dev]"
python -m pytest waspnest/tests -q
```

You can also run the suite with Python's standard library test runner and the two standalone test modules.

```powershell
python -m unittest discover -s waspnest/tests -q
python -m waspnest.tests.test_fixes
python -m waspnest.tests.test_noise_and_crn
```

For a viewer run configuration, set the module to `waspnest.viewer` and the arguments to `--demo 3d` or `--demo 2d`. Run or debug it with the same interpreter and working directory.

## Step a 2D scenario

Run this as a script and set a breakpoint in `walk`. Inspect `observation` on the first and second calls to see how a completed scan reaches the policy on the next tick.

```python
from random import Random

from waspnest import Action, AgentState, Observation, Policy, RescueObject, Scenario, Simulation, World


def walking_policy(agent_id: str, rng: Random) -> Policy:
    def walk(observation: Observation) -> Action:
        return Action(speed=2, heading=0)

    return walk


scenario = Scenario(
    world=World(30, 20),
    agents=(AgentState("searcher", 2, 3),),
    objects=(RescueObject("subject", 12, 3),),
    steps=2,
    stop_on_all_found=False,
)
simulation = Simulation(scenario, walking_policy, seed=7)
first = simulation.step()
second = simulation.step()

assert (first.agents[0].x, first.agents[0].y) == (4, 3)
assert dict(second.detections)["searcher"][0].object_id == "subject"
assert simulation.termination == "horizon"
```

## Record and inspect a 3D run

```python
from math import pi
from tempfile import mkdtemp

from waspnest import Action, AgentState, Experiment, RescueObject, Results, Scenario, World3D


def climbing_policy(agent_id, rng):
    def climb(observation):
        return Action(speed=6, pitch=pi / 2)

    return climb


scenario = Scenario(
    world=World3D(100, 100, 40),
    agents=(AgentState("searcher", 10, 10, z=4),),
    objects=(RescueObject("subject", 10, 10, z=18),),
    steps=3,
    stop_on_all_found=False,
)
results = Experiment(scenario, {"climb": climbing_policy}, seed=7).run(replay=True)
directory = results.export(mkdtemp(prefix="waspnest-replay-"))
loaded = Results.load(directory)

assert loaded.replays[0].snapshots[1].agents[0].z == 10
print(directory)
```

Pass the printed path as the first argument to `python -m waspnest.viewer`. Add `--policy climb --trial 0` to select one recorded run. The viewer chooses a projection from the recorded coordinates. `Results.export` expects a new or empty directory. It writes `manifest.json` and `trials.csv`, plus `replay.jsonl` when replay snapshots were recorded.

In an IDE console, you can also open a `Results` object or an exported results directory directly with `ReplayViewer` from [viewer.py](waspnest/viewer.py). For a standalone `Replay`, pass `world=` to draw the built-in world geometry.

## Follow a tick in the debugger

1. Start at `Simulation.step` in [simulation.py](waspnest/simulation.py). The policy receives an `Observation` containing its current pose estimate or true pose, prior scans, messages due now, and optional pre-move neighbors. The initial observation has no prior scans.
2. Step into the policy and examine its `Action`. The simulator resolves message routes against pre-move poses. A link with zero extra delay delivers on the next policy call.
3. Step over movement and inspect the resolved agents and objects. Contacts and `SweptSensor` use straight paths between the previous and resolved positions. Endpoint sensors inspect the resolved tick-end positions.
4. Inspect the returned `Snapshot` for evaluator data. `snapshot.agents` contains true poses and `pose_estimates` holds noisy overrides. A 2D `object_positions` row is `(id, x, y)`. A 3D row is `(id, x, y, z)`. Bearing associations and object truth are evaluator data. The policy gets anonymous `Bearing` measurements.

`Simulation.snapshot` starts at step zero. Once `termination` is set, call `reset()` before stepping again. Call `reset(seed=...)` to replace the seed. Use `Experiment.run` to compare policies against the same scenario realization and trial seed. If a policy, simulation, or metric raises, the default is to propagate that error. For a batch that should continue after a failed policy trial, use `on_error="record"` and inspect `results.manifest["errors"]`.

`Experiment.run(..., workers=8)` and `sweep(..., workers=8)` schedule one complete
paired trial index per worker. Processes are preferred for CPU-bound simulations;
threads are available explicitly and as a warned automatic fallback. Workers
return local outcome batches, and the parent merges them in seed order. Use
module-level factories, fresh per-run callback state, and supplied RNG streams;
see the [parallel experiments tutorial](docs/tutorials/07-parallel-trials.md).

## Configure observations, links, and evaluation

- Use `min_separation_m` to request minimum spacing after movement. Separation resolves pairs in agent ID order and can be limited by walls, terrain, and other agents. `collision_radius_m` counts contacts along the resolved paths.
- Use `neighbor_mode="relative"` with a `neighbor_topology` to populate `observation.relative_neighbors`. With `neighbor_delay_steps=n`, the first `n` observations are empty. Each later measurement uses the range and body frame from step `observation.step - n`. To reconstruct a world position, compose the reading with the observer's pose estimate from that step.
- Use `Action(neighbor_radius_m=15)` to set an agent's observation range starting
  on the next tick, independent of communication. `AgentProfile.neighbor_radius_m`
  sets its starting value; `reset_neighbor_radius=True` restores that value.
  Use `broadcast_radius_m`, `recipient_ids`, and `request_id` on an outgoing
  action for adaptive radio protocols. See [the API and examples](docs/adaptive_sensing_and_communication.md).
- Use `LocalDelaunay(radius_m=15)` to mesh the sites within each agent's range. For adaptive range, set `expand=(5, 2, 15, 3)` to start at 5 m and grow in 2 m increments up to 15 m until the observer has three incident links. Agents at the same position share a site and connect to each other and to all agents at adjacent sites. `graph_discrepancy()` pools local arcs over ticks and reports the share absent from the range-filtered global mesh. [Topology implementation](waspnest/network.py)
- Pass `mission=all_localized(2.0, within_s=30)` to `Experiment` to require a fix within 2 m for every object by 30 s. The reporting tick determines whether the fix meets the deadline. The measurement timestamp determines where to interpolate the object's true position. Each fix credits its nearest object, with ties resolved by object ID. The gated `fix_error`, `ghost_fix_rate`, and `localized_fraction` metrics use the same matching rule. [Fix matching](waspnest/_fixes.py)
- `Network(..., delay_s=2.0)` measures latency from the sending policy call to the receiving call. `delay_s` must be a multiple of the scenario's `dt`, and delivery takes at least one tick. The legacy `delay_steps` setting counts extra ticks after the next call. Each sender allocates its UTF-8 payload budget in recipient ID order. After allocating bytes, the simulator combines the configured delivery probabilities and makes one packet-loss draw. Burst state advances per directed link even during silent ticks. `sent_bytes` counts all attempts, including budget and loss drops. `received_bytes` counts the messages delivered to policies before the run ends. [Channel execution](waspnest/simulation.py)
- `Results.error_summary()` counts recorded execution errors. `summarize()` reports success rates for all trials and for valid trials. The paired analyses and Kaplan-Meier reject recorded errors by default. Use `errors="exclude"` to omit an errored trial and its counterpart in a paired comparison, or to omit just the errored trial in Kaplan-Meier. Use `errors="include"` to use recorded outcomes and elapsed times. [Trial analysis](waspnest/analysis.py)

## Roadmap progress

The failure-handling, relative-neighbor, local Delaunay, localization, communication, viewer, statistics, and calibration capabilities described here are implemented. Their regression tests cover paired randomness, motion at world boundaries, delayed observations and fixes, legacy exports, and a seeded baseline. Multi-view triangulation and isotropic 3D bearing noise remain future work. See `RELEASING.md` for release checks and publishing instructions.

## Coordinate conventions

| | 2D | 3D |
| --- | --- | --- |
| Built-in world | `World(width, height)` | `World3D(width, height, depth, min_z=0)` |
| Positions | `x`, `y` | `x`, `y`, absolute `z` |
| Steering | `heading` | `heading` and `pitch` |
| Obstacle | `RectangleObstacle` | `BoxObstacle` |
| Terrain | Affects sight lines. The ray endpoint height is `height_agl_m` above terrain. | Affects movement and sight lines. The ray endpoint height is absolute `z`. |

Distances are in metres, time is in seconds, and angles are in radians. Heading turns counterclockwise from +x. Pitch ranges from −π/2 to π/2. Heading and pitch have individual turn caps, and `max_speed` caps total commanded speed. A 3D `PositionFix` also requires `z`. `IdealSensor`, `DetectionSensor`, and `SweptSensor` use the active dimensions for distance. `BearingCamera` reports body-relative azimuth in 2D and azimuth plus elevation in 3D.

## Find an extension point

Use IDE hover on a public type for its contract and Go to Definition to find the implementation.

| Task | Source to open |
| --- | --- |
| Change scenario settings, action fields, or coordinate sensors | [models.py](waspnest/models.py) |
| Inspect tick order, policy callbacks, missions, or metrics | [simulation.py](waspnest/simulation.py) |
| Inspect 3D bounds, obstacle entry, or terrain contact | [world3d.py](waspnest/world3d.py) |
| Change bearing cameras or localization | [sensing.py](waspnest/sensing.py) |
| Change detection curves or scan calibration | [calibration.py](waspnest/calibration.py) |
| Change direct neighbors or communication topology | [network.py](waspnest/network.py) |
| Change paired trials or export and load results | [experiment.py](waspnest/experiment.py) |
| Change localization metrics or trial summaries | [metrics.py](waspnest/metrics.py) and [analysis.py](waspnest/analysis.py) |
| Change replay controls or projection | [viewer.py](waspnest/viewer.py) and [_replay_scene.py](waspnest/_replay_scene.py) |

- Build a custom world by implementing `WorldModel` or `WorldModel3D` with `contains`, `resolve_move`, and `to_dict`. A 3D world declares `dimension = 3`. Both protocols allow an optional `line_of_sight(start, end)` hook using the coordinates in the table. Pass `world_loader=` to `Scenario.from_dict` to reconstruct a custom world from its configuration.
- Implement `Sensor.observe` for coordinates or `BearingSensor.observe_bearings` for bearings. The simulator deep-copies each sensor per agent and trial. Use the supplied random streams so paired runs stay reproducible. For experiment manifests, `to_dict()` describes a sensor with a JSON-ready configuration and a `kind`. Recreate custom sensors in your Python scenario construction code.
- Supply mission and metric factories that take the `Scenario` and return callbacks receiving `(previous, current, final)`. A mission returns `Outcome(success, stop)` and receives its horizon flag. A metric returns a finite number or `None` and receives the termination flag after the mission decision. Trial rows retain each metric's last value.

Run the corresponding tests while changing these contracts. [test_3d.py](waspnest/tests/test_3d.py) exercises geometry, sensing, and replay compatibility, [test_viewer.py](waspnest/tests/test_viewer.py) exercises viewer playback, and [test_noise_and_crn.py](waspnest/tests/test_noise_and_crn.py) covers seeded comparisons.
