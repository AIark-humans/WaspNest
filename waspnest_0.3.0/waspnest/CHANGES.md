For IDE setup, debugging, and extension points, see the [developer guide](../DEVELOPMENT.md).

# 0.3.0

- Introduced a standalone 2D `ScalarField` with regular-grid construction,
  cell and bilinear sampling, seeded additive drawing, independent field
  transformations, and elementwise arithmetic.
- Added field-owned `superimpose()` (pointwise addition by default), overlap
  detection, and automatic ordered composition of `Scenario.fields` at
  simulation initialization/reset. Custom field subclasses can override the
  interaction; local policies receive `Observation.field_value`. The combined
  field is static within each run. Field manifests retain original rasters and
  identify custom field types for explicit reconstruction.
- Added a scalar-field tutorial, API reference, and regression tests.
- Added seed-level parallel `Experiment.run` and `sweep` execution with
  `workers` and `backend` options. Process and thread workers retain paired
  random streams, private scenario copies, deterministic output order, replay
  recording and error handling. Added a parallel tutorial and regression tests.

- Added pairwise world-level `InteractionLaw` callbacks and `RadialInteraction`
  (attraction/repulsion), with simultaneous displacement, optional swept
  proximity, deterministic per-pair RNG and 2D/3D world constraints.
- Added dynamic agent removal from interaction handles, `Action(delete=True)`
  and `Simulation.agent(id).delete()`. Removal updates sensing, network
  membership, delayed observations, trial termination, and replay traces.
  Added a tutorial and regression tests.
- Added `NeighborhoodInteraction`, queued `Simulation.spawn_agent()` lifecycle
  support and terminal-pose/birth replay events. New agents obtain independent
  policy, sensor, pose and network state; tests cover delayed observations.

# 0.2.0

- First public release, based on 0.2.0.dev7. The 2D/3D engine and adaptive sensing and communication API are retained.
- Improved numerical precision for very small calibrated detection probabilities.
- Installed wheels no longer attribute experiment provenance to an unrelated Git repository containing their virtual environment.
- Added PyPI metadata, an installation quickstart, benchmark dependencies, and a release verification procedure. Historical benchmark results still identify the exact development wheels used.

# 0.2.0.dev7

- Policies can change their own neighbor sensing radius with
  `Action.neighbor_radius_m`, effective on the next observation. Initial
  overrides use `AgentProfile.neighbor_radius_m`; `reset_neighbor_radius=True`
  restores the initial setting. Delayed readings retain their sample-time
  radius and pose.
- `Action.broadcast_radius_m`, `recipient_ids` and `request_id` support
  variable-range broadcasts, directed sends and request/reply correlation.
  Topology, send-time geometry, channel loss, bandwidth and latency are
  unchanged. Neighbor and network range settings remain separate.
- Replay frames record neighbor radii, outgoing transmissions, and delivered
  message metadata; older replay files still load.

# Earlier roadmap updates

- Delaunay meshes support co-located agents. Optional `min_separation_m` adds best-effort separation through world movement constraints.
- Trial analysis reports execution errors separately. Paired tests and Kaplan-Meier now require an explicit choice when results contain errors.
- Added body-frame neighbor measurements, local Delaunay topologies, and a metric for comparing local and global meshes.
- Added the `all_localized` mission and gated fix, ghost fix, and localization coverage metrics. Time-aligned scoring uses interpolated object positions for measurements between ticks.
- Networks support latency in seconds, deterministic payload budgets, distance-dependent delivery, and directed burst loss. Trial exports append `sent_bytes`, `received_bytes`, and `dropped_bandwidth_count`. Older exports still load.

# Replay viewer

Launch the viewer from the directory that contains the `waspnest` package. It
uses Matplotlib for the desktop window (`python -m pip install matplotlib`).

```powershell
python -m waspnest.viewer --demo 3d
python -m waspnest.viewer --demo 2d
python -m waspnest.viewer path/to/results --policy search --trial 0
```

Create a results directory with `experiment.run(replay=True).export("results")`.
The viewer selects 2D or 3D for each recorded run. Drag the 3D plot to orbit and
scroll to zoom in either view. Use the timeline to scrub, Space to play or
pause, and the left and right arrow keys to step through recorded frames.
Previous and Next run appear when the results contain multiple matching runs.

You can also open an in-memory result with
`from waspnest.viewer import ReplayViewer` and `ReplayViewer(results).show()`.

# 2D and 3D scenarios

`World(width, height)` selects 2D. `World3D(width, height, depth)` selects 3D.
Both run through `Scenario`, `Simulation`, and `Experiment` with the same policy
factory signature.

```python
from math import pi

from waspnest import Action, AgentState, RescueObject, Scenario, Simulation, World3D

scenario = Scenario(
    World3D(100, 100, 40),
    agents=(AgentState("searcher", 10, 10, z=4),),
    objects=(RescueObject("subject", 10, 10, z=18),),
)

def climbing_policy(agent_id, rng):
    return lambda observation: Action(speed=6, pitch=pi / 2)

snapshot = Simulation(scenario, climbing_policy).step()
assert snapshot.agents[0].z == 10
```

- In 3D every agent, object, and reported position fix has an absolute `z` in
  metres. World elevations span `min_z` (default `0`) to `min_z + depth`.
  The 2D `height_agl_m` field supplies sight-line height above the terrain.
- `heading` turns counterclockwise from +x. In 3D `pitch` runs from `-pi/2`
  (down) to `pi/2` (up). `max_speed` caps total commanded speed. `max_turn_rate`
  caps heading and pitch individually. `RescueObject.vz` sets vertical drift.
- `BoxObstacle` and `TerrainGrid` constrain 3D motion and sight. Sensor and
  communication radii, nearest-neighbor ranking, and pair contacts use spatial
  distance. The agent's pointing direction defines the axis of its 3D neighbor
  field of view.
- `BearingCamera` reports body-relative azimuth and elevation in a cone in 3D.
  `triangulate` returns a 3D fix from the nearest points on the two forward rays.
  `DelaunayGraph` supports planar and volumetric meshes with optional SciPy.
- In 3D, replay object truth rows are `(id, x, y, z)`. 2D truth rows use
  `(id, x, y)`. `Scenario.from_dict` and `Results.load` accept older 2D data.
  Custom 3D worlds implement `WorldModel3D` and can provide a `world_loader`
  when reconstructing the scenario.

# 0.2.0.dev6 (from dev5)

Seeded results differ from dev5: all engine randomness is now keyed (see below). Nothing
else about the API changed for existing scenarios; every new option defaults to off.

## Configurable noise (all default to none; set per scenario, override per agent via AgentProfile)
- `MotionNoise` (`Scenario.motion_noise`): `speed_scale`, `speed_noise_per_sqrt_s`,
  `heading_diffusion_rad_per_sqrt_s`, `position_diffusion_m_per_sqrt_s`, `wind_mps`.
  Random terms are per-sqrt-second rates, so accumulated error does not depend on `dt`
  (tested). Applied after speed/turn caps and before walls and obstacles.
- `PoseDrift` (`Scenario.pose_drift`): random-walk bias on the agent's own pose estimate,
  on top of any `PoseNoise`. True motion and sensing are untouched.
- Neighbor observation: `neighbor_fov_rad` (field of view about the observer's heading) and
  `neighbor_line_of_sight` join `neighbor_radius_m` and `neighbor_noise`.

## Localization metrics (`waspnest.fix_error`, `waspnest.pose_error`)
- `fix_error("mean"|"max"|"last")` scores `Action.fix` against the nearest true object at the
  fix time; `pose_error("final"|"time_mean"|"max", component="position"|"heading")`.

## Event-aligned common random numbers
- Detection draws are keyed by (seed, agent, tick, object); clutter by (agent, tick); link loss
  by (sender, recipient, tick); neighbor and motion noise by agent/peer and tick. The same
  event now gets the same draw under every policy (tested: an object's detection no longer
  changes when unrelated objects enter range). Pose noise and drift were already aligned.
  Cost: about 15% runtime on a 40-agent benchmark. Custom sensors still receive a
  `random.Random`, keyed per (agent, tick) but not per object.

# 0.2.0.dev5 (from dev4)

Existing non-bearing scenarios reproduced dev4 results bit-for-bit.

## Validity
- **Detection no longer depends on the time step (opt-in).** `DetectionSensor` and
  `BearingCamera` take `calibration_dt_s`: the scan interval at which `probability` /
  `detection_curve` were measured. They are converted to a constant hazard,
  `1-(1-p)**(dt/calibration_dt_s)` (`scan_probability`). Default `None` keeps old behaviour.
- **Clutter stream decoupled from true hits.** The hit shuffle used to consume clutter
  random numbers in proportion to the number of true detections. It now uses a private
  generator seeded by one fixed draw per scan. Changes seeded bearing+clutter results.
- **Neighbor observation can be limited and noisy.** `Scenario(neighbor_radius_m=...,
  neighbor_noise=PoseNoise(...))`, with a per-observer stream. Defaults keep the exact,
  unlimited oracle. Both require `neighbor_topology`.

## Analysis
- `Trial.first_success_s` (mission completion time, survives `stop_on_all_found=False`)
  and `Trial.detection_times` (first reading per object).
- `kaplan_meier` (failures censored, not dropped), `mcnemar_exact`, `errors` and completion
  stats in `summarize`, Wilson whiskers in `plot_success`.

## Robustness / provenance
- `Experiment.run(on_error="record")` stores a failing trial (e.g. coincident agents under
  `DelaunayGraph`) as `error:<Type>` instead of discarding the run; `sweep` forwards it.
- `Results.load` (trials, manifest, replays) mirrors `export`.
- Manifest adds dependency versions, git commit, callback source hashes, and
  `functools.partial` arguments in the callback identity.
- NumPy scalars accepted for seeds, counts, loss/radius and metrics; exports serialize them.
  (Line endings normalized to LF.)

## Not changed (needs a design decision)
Endpoint-only bearing scans can step over targets (no swept bearing camera); no
association model for fixes beyond the nearest-object rule in `fix_error`.
