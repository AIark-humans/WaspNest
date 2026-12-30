# Validation benchmarks

These cases test an installed WaspNest package, not a separate simulator or a replay of saved waypoints. The results below were run against the unmodified WaspNest 0.2.0.dev6 wheel.

## Mobile sensor coverage

[Liu et al., *Dynamic Coverage of Mobile Sensor Networks*, Theorem 1 and Eq. (3)](https://arxiv.org/pdf/1101.0376#page=6) predict point coverage in an ideal planar Poisson sensor field. WaspNest used straight-line motion, its built-in swept-radius sensor, a stationary observation point, and a sampling window large enough that no sensor outside it could reach the point within the observation time.

Two independent batches of 10,000 layouts (seeds 1031 and 6103) were each run with moving sensors and with the same sensors held stationary. Density: 0.002 per square meter; radius: 5 m; horizon: 35 s; mobile speed: 1 m/s.

| Case | Detected | WaspNest | Theory | 95% Wilson interval |
| --- | ---: | ---: | ---: | ---: |
| Moving | 11,547 / 20,000 | 57.74% | 57.56% | 57.05–58.42% |
| Stationary | 2,944 / 20,000 | 14.72% | 14.54% | 14.24–15.22% |

This validates one analytical case under ideal sensing, not the full paper or hardware performance.


## Decentralized average consensus

[Olfati-Saber and Murray (2004)](https://authors.library.caltech.edu/records/t2gnt-vd720) connect the convergence speed of linear consensus to network connectivity. This check uses the fixed, undirected, no-delay case; it does not reproduce the paper's switching-network or delay experiments.

Six agents on a unit-radius hexagon move toward their neighbors using only pre-move neighbor poses from WaspNest. With a 0.05 s step, the explicit Euler update predicts that this initial mode's radius scales by (1 - dt × lambda) each step. Its Laplacian eigenvalue is 1 on the ring and 6 on the complete graph.

| Neighbor graph | Predicted RMS radius after 20 steps | WaspNest RMS radius |
| --- | ---: | ---: |
| Ring | 0.3584859224 m | 0.3584859224 m |
| Complete | 0.0007979227 m | 0.0007979227 m |

Across both graphs, absolute pose error was at most 5.1e-15 m and measured centroid drift was zero. This is a numerical check of movement and neighbor topology under the same discretization, not a hardware accuracy claim.

Run from the project root after installation: `python docs/consensus_benchmark.py`. To test an exact build, pass `--wheel path/to/waspnest.whl`.

## Local triangle flocking

Li, Wang, and Li (2024) report that three robots following local formation and velocity-alignment rules converge to an equilateral triangle with 10-unit spacing. Figure 4 compares four starting configurations with zero to three edges longer than twice the target spacing. The WaspNest reconstruction places robots at representative coordinates for each case and uses body-relative neighbor measurements with the paper's 25-unit sensing radius and 2-unit/s speed cap, mapped to metres and metres per second. Each robot uses its compass heading and consecutive relative readings to compute its own steering. [Paper and Figure 4](https://www.nature.com/articles/s41598-024-83703-x)

The source checkout and the unmodified 0.2.0.dev6 wheel gave identical results. All three sides stayed within 0.1 m of 10 m for the final five seconds in every run. Settling time is the first tick from which all three sides stayed within that tolerance through the 45 s horizon.

| Initial edges longer than 20 m | Settling time, 20 ms step | Settling time, 10 ms step | Largest error in final 5 s, 20 ms step |
| ---: | ---: | ---: | ---: |
| 0 | 8.94 s | 8.94 s | 0.74 mm |
| 1 | 25.02 s | 25.03 s | 0.38 mm |
| 2 | 26.80 s | 26.80 s | 2.86 mm |
| 3 | 22.80 s | 22.81 s | 0.38 mm |

These runs reproduce the reported convergence behavior. The initial coordinates, synchronous update cadence, integrator steps, and tolerance are specific to this reconstruction. The times are WaspNest measurements for the chosen layouts.

Run from the directory containing `pyproject.toml` with `python docs/triangle_flocking_benchmark.py`. Pass `--wheel dist/waspnest-0.2.0.dev6-py3-none-any.whl` to check the packaged build.


## 25-UAV uniform sweep coverage

The WaspNest reconstruction of Jamshidpey and Liu's sweep experiment uses 25 drones in `World3D` and scores entries into 1,600 one-metre cells of a 40 m by 40 m arena. Sampling drones fly at 1.5 m and sample while moving at up to 1 m/s. The formation methods start with a 20-drone sampling line and five supervisors at 4 m, with ideal tracking of the brain's commands. The decentralized methods start with all 25 drones at sampling altitude, spaced by at least 1.5 m within the paper's starting strip. Both density-reduction controllers use WaspNest broadcasts with the paper's link radii and a one-tick delivery delay. [Paper and Table I](https://arxiv.org/html/2409.11116v2)

The released SoNS-BS logs add complete rows at a 25-tick interval during straight travel at 1 m/s, which gives the 40 ms tick used here. All 30 deterministic reference logs first reach full coverage at step 2,574 and end at step 2,614, the value in Table I. The five stochastic reference rows report their first full-coverage tick. Negating the archive's deviation magnitudes reproduces the published uniformity means for all six methods. [Original trial logs](https://doi.org/10.5281/zenodo.13764325)

The WaspNest scorer counts one visit per continuous cell occupancy by a sampling drone, including the first eligible scan after a pause. It stops at the first tick with all cells visited. Total coverage uniformity is the negative mean absolute deviation from the median visit count. Local coverage uniformity applies that calculation to all 961 overlapping 10 m by 10 m windows at one-cell strides and averages the results. Zero is perfect uniformity. The reconstruction uses ideal position-based boundary sensing and kinematics, a 90°/s turn rate for decentralized drones, and a 2 m/s tip speed during formation preparation. The released archive contains aggregate logs without controller code, seeds, or drone trajectories.

All 51 WaspNest 0.2.0.dev6 runs completed. The reported WaspNest means use seeds 1–10 for each stochastic method and one deterministic run. The reference means use the paper's 30 runs per method. PM is the pheromone-based method, and LDR denotes local density reduction.

| Method | Paper CCT (steps) | WaspNest CCT (steps) | Paper total uniformity | WaspNest total uniformity | Paper local uniformity | WaspNest local uniformity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SoNS-BS | 2,614.0 | 2,488.0 | 0.000 | 0.000 | 0.000 | 0.000 |
| SoNS-RW | 10,194.5 | 13,126.0 | −1.244 | −1.518 | −0.862 | −1.012 |
| RB | 15,420.0 | 10,192.6 | −2.093 | −1.907 | −1.950 | −1.799 |
| LDR-Random | 16,580.1 | 12,306.8 | −2.030 | −2.286 | −1.899 | −2.175 |
| LDR-Repulsive | 16,059.2 | 10,291.8 | −2.024 | −1.931 | −1.882 | −1.832 |
| PM | 22,332.8 | 11,535.8 | −1.566 | −1.735 | −1.397 | −1.502 |

SoNS-BS reproduced the once-per-cell result with 1,600 visits. The WaspNest sweep was 86 ticks earlier than the first full-coverage tick in the authors' deterministic runs. SoNS-RW retained the best global and local uniformity among stochastic methods and ranked last on mean completion time in this reconstruction. Its mean completion time was 28.8% above the published value, while WaspNest's random-billiards mean was 33.9% below the published value.

Run from the directory containing `pyproject.toml` with the [benchmark script](sweep_coverage_benchmark.py). The optional dataset argument recomputes reference statistics from the original archive. The deterministic method runs once. The stochastic methods use new seeds, with layouts paired across the decentralized methods.

```powershell
python docs/sweep_coverage_benchmark.py --trials 10 --workers 10 --output build/sweep-coverage-rerun.jsonl --dataset build/Jamshidpey2024Multi-UAVUniformSweepCoverageDataset.zip
python docs/sweep_coverage_benchmark.py --summarize build/sweep-coverage-10-seeds.jsonl --dataset build/Jamshidpey2024Multi-UAVUniformSweepCoverageDataset.zip
```


## SPACE indoor exploration at 64 robots

The WaspNest replication uses the 16 HouseExpo floor plans and seeds 1–20 from the authors' `he_sweep.csv`, for SPACE (`stig`) and the greedy nearest-frontier baseline (`frontier`). The authors' HouseExpo generator produced the wall boxes, grid dimensions, deployment boxes, and controller settings. The reconstructed reachable-cell counts are consistent with the recorded final coverage of all 640 reference runs at CSV precision. [Paper and Table I](https://arxiv.org/html/2606.29372v1#S6) · [Original results](https://github.com/SenseLabRobo4111/SPACE/blob/master/gonogo/results/he_sweep.csv) · [HouseExpo archive](https://github.com/TeaganLi/HouseExpo/tree/master/HouseExpo)

The experiment uses 0.1 s control ticks, the 1.5 m occupancy reveal radius, frontier updates every four ticks, and the published HouseExpo controller and decay settings. It reproduces the source's circular occupancy reveal, which includes cells behind walls. The relative neighbor inputs exclude occluded robots, and the proximity adapter casts the stock foot-bot's 24 rays. The contact scorer uses tick-end centre distances strictly below 0.22 m after the first 50 ticks and normalizes by robot count and measured time. [HouseExpo scenario generator](https://github.com/SenseLabRobo4111/SPACE/blob/master/gonogo/gen_houseexpo.py) · [Controller](https://github.com/SenseLabRobo4111/SPACE/blob/master/gonogo/src/explore_controller.cpp) · [Field updates and scorer](https://github.com/SenseLabRobo4111/SPACE/blob/master/gonogo/src/explore_loop_functions.cpp)

The port reconstructs the seeded deployment from the stock ARGoS Mersenne Twister stream and disk rejection placement. The accepted ARGoS poses are unavailable in the CSV. WaspNest integrates wheel commands through its 2D movement and heading API, clips motion at wall clearance, and resolves disk overlaps with its minimum-separation solver. These choices approximate the ARGoS rigid-body motion and contacts.

All 640 WaspNest runs reached 95% coverage. Each row below averages 320 matched runs. Contact rates count close-pair events per robot per 100 measured ticks.

| Controller | ARGoS ticks to 95% | WaspNest ticks to 95% | ARGoS contact rate | WaspNest contact rate | Mean absolute paired time difference (ticks) |
|---|---:|---:|---:|---:|---:|
| SPACE | 870.25 | 865.17 | 0.002671 | 0.002688 | 56.40 |
| Nearest frontier | 853.92 | 856.71 | 0.045560 | 0.047930 | 48.22 |

The mean contact rate for SPACE was 17.83 times lower than nearest frontier in WaspNest and 17.06 times lower in the authors' CSV. SPACE took 0.99% longer to reach 95% coverage in WaspNest and 1.91% longer in ARGoS. The median absolute time difference per matched run was 18 ticks for SPACE and 15 ticks for nearest frontier.

Run from the directory containing `pyproject.toml` with NumPy, SciPy, Numba and Matplotlib available. The commands use the authors' `gen_houseexpo.py` and reference CSV from `build/` and the selected JSON files extracted from the HouseExpo archive into `build/space-houseexpo/`.

```powershell
$env:NUMBA_CACHE_DIR = Join-Path (Get-Location) 'build/space-numba-cache'
python -B docs/space_coverage_benchmark.py --reference build/space-houseexpo-64-reference.csv --configs build/space-houseexpo-configs --maps build/space-houseexpo --generator build/space-gen_houseexpo.py --prepare-only
python -B docs/space_coverage_benchmark.py --reference build/space-houseexpo-64-reference.csv --configs build/space-houseexpo-configs --workers 10 --output build/space-64-rerun.csv
```

## SPACE full experiment

Table I and the safety–speed plot compare five controllers at 16, 32, 64, 128, and 256 robots. The published CSVs contain 8,000 HouseExpo and 1,600 KTH trials. The sweep uses the published seeds and matches each trial by dataset, map, method, swarm size, and seed. The random-walk reference mentioned in the methods has no rows in either of the paper's two main sweep CSVs. [Paper](https://arxiv.org/html/2606.29372v1#S5) · [HouseExpo CSV](https://github.com/SenseLabRobo4111/SPACE/blob/master/gonogo/results/he_sweep.csv) · [KTH CSV](https://github.com/SenseLabRobo4111/SPACE/blob/master/gonogo/results/kth_sweep.csv)

The KTH XML files come from the pinned research mirror below. The two original generators create size-dependent deployment boxes and preserve the original collision geometry and scoring raster. KTH's 0.15 m physical raster and the scoring grid can have slightly different cell sizes because the generator rounds the cell count. The same WaspNest motion and sensing model described above runs all five controllers. In MinPos, equal-sized region counts and equal robot-to-region distances use stable ordering. The condition of equal values has no specified tie order in the authors' C++ sort. [KTH XML mirror](https://github.com/lwcworld/topoexpsearch_MBM/tree/adc5d2842626939aa7a90e672b79719fe5f2c5d8/dataset/dataset_kth) · [Scenario generators and controller source](https://github.com/SenseLabRobo4111/SPACE/tree/master/gonogo)

The CSV retains both completion time and the actual stop tick. For comparison with Table I, the summary includes capped trials at their stop tick and gives the number that reached 95% separately. Path per area is metres travelled per covered reachable grid cell, as implemented in the source. The report computes paired differences over equal map-and-seed sets and checks the contact reduction, coverage cost, and Pareto placement by swarm size.

The commands below assume the same data directories used by the experiment. Put the authors' two generator files together in `build/space-author-generators/` so the KTH generator can import the HouseExpo generator.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:NUMBA_CACHE_DIR = Join-Path (Get-Location) 'build/space-numba-cache'
python -B docs/space_coverage_benchmark.py --reference build/space-he_sweep.csv --configs build/space-houseexpo-full-configs --maps build/space-houseexpo --generator build/space-author-generators/gen_houseexpo.py --workers 10 --resume --output build/space-houseexpo-full-matched.csv
python -B docs/space_coverage_benchmark.py --dataset kth --reference build/space-kth_sweep.csv --configs build/space-kth-configs --maps build/space-kth-xml --generator build/space-author-generators/gen_kth.py --workers 10 --resume --output build/space-kth-full-matched.csv
python -B docs/space_coverage_report.py --dataset HouseExpo build/space-he_sweep.csv build/space-houseexpo-full-matched.csv --dataset KTH build/space-kth_sweep.csv build/space-kth-full-matched.csv --output-dir build/space-paper-results
```


## SAREnv wilderness search: environment 19

The [2025 SAREnv paper](https://doi.org/10.3390/drones9090628) illustrates three-agent search patterns on its medium environment 19 in Figure 5. This test used the published prior grid and metadata, code revision 0f2d344d17c0b9c18cec2176dd9b171beba727d6, and example 04's three-agent, 350 km combined budget. Its Concentric Circles and Pizza Zigzag planners generated the paths from the map. WaspNest 0.2.0.dev6 executed the paths in a planar world. The same distance-sampled circular footprint scorer was applied separately to the source paths and WaspNest positions.

| Pattern | Reference prior probability covered | WaspNest prior probability covered | Matched footprint cells |
| --- | ---: | ---: | ---: |
| Concentric Circles | 23.7283% | 23.7283% | 25,598 |
| Pizza Zigzag | 24.6725% | 24.6725% | 25,351 |

The medium crop retains 29.5799% of the original map's prior; the table percentages are not renormalized to the crop. Pizza Zigzag covered slightly less geometric area (22.91 vs. 23.12 square kilometers) but more probability mass. This is a Figure 5 case-level integration check; the numerical references were generated from the authors' code, not taken from a published table. It does not reproduce the Figure 6 aggregate, model flight dynamics or terrain occlusion, or validate WaspNest's native sensing.


## Adaptive sensing and communication (0.2.0.dev7)

The new [Section IV benchmark](cortes_adaptive_protocols.py) exercises the
radius-adjustment and two distributed asynchronous coverage protocols from
[Cortés et al. (2004)](https://arxiv.org/abs/math/0212212). Unlike the older
dev6 approximations, Algorithm I sends finite-radius position requests and
directed, correlated replies through the WaspNest channel; Algorithm II
obtains only the actual radius-limited observations and detects active
Voronoi neighbors from successive measurements.

One reconstruction uses uniform density on a unit square, four agents
initialized near its quadrant centers (seed 11), 50 ms ticks, 300 s horizon,
and a deliberately undersized initial radius of 0.15 m. The exact
quadrant-centroid configuration has objective integral 1/24, or
0.0416666666667 square metres. Initial cost is 0.0470803720764.

| Measurement | Communication I | Sensing II |
| --- | ---: | ---: |
| Final objective | 0.0416666666925 | 0.0416666666667 |
| Objective reduction | 11.4989% | 11.4989% |
| Maximum final centroid residual | 3.54e-6 m | 1.11e-15 m |
| Radius expansion events | 259 | 1,071 |
| Delivered packets | 5,920 | 0 |
| Monitoring-triggered reevaluations | n/a | 942 |

The scripts reconstruct the paper's algorithmic convergence result rather
than reproduce unpublished numerical trajectories. The communication
variant pauses requests during the bounded reply window, and both protocols
use full-domain polygon clipping for a conservative sufficient radius,
discrete local schedules and one-tick ideal communication. Range expansions
occur on subsequent ticks, not within a frozen instantaneous observation.

```powershell
python docs/cortes_adaptive_protocols.py --wheel dist/waspnest-0.2.0.dev7-py3-none-any.whl --initial-radius .15 --output build/cortes-adaptive-dev7.json
```

The JSON output includes the exact wheel SHA-256, initial and final poses,
cost trace, convergence residual and protocol counters.
