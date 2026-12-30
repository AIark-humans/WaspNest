# Expanded 2004 swarm-paper reproduction

Package: WaspNest 0.2.0.dev6, imported directly from the original wheel.
SHA-256: d677a06f8afd7ac52713f885bba4c7a38a2e5e217cae30d44313ca131acfd5e7.

These are reconstructions of the **published numerical scenarios and analytical
stability classifications**, not exact source-data replications. Neither paper
supplies machine-readable initial poses, simulation trajectories, or integration
settings. The numerical experiments use explicitly recorded representative initial
conditions and WaspNest movement, neighbor observations, and messaging. NumPy,
Numba, and Matplotlib are used for controller math, scoring, and visualization, not
for a second simulator.

## Cortés, Martínez, Karatas & Bullo (2004)

[Coverage control for mobile sensing networks](https://arxiv.org/abs/math/0212212),
IEEE Transactions on Robotics and Automation 20(2), 243–255.
The preprint's figures 2–6 give the controller, robot counts, and spatial densities.
The polygon coordinates, exact poses, total simulated duration, and integration
step are not specified numerically. The reconstruction uses a representative convex
octagon, density center at the origin and reproducible random initialization
(seed 11). The paper's Mathematica numerical examples compute the global bounded
Voronoi partition; the reconstruction obtains the same inputs independently in
each WaspNest policy via Complete neighbor topology and clips each agent's cell.
The normalized objective is integrated weighted squared sensor distance divided
by total density mass. It is not a published numerical endpoint.

| Figure | Agents | Control | Initial cost | Final cost | Reduction | Max final centroid error |
|---|---:|---|---:|---:|---:|---:|
| 2 | 32 | Gaussian, first-order, gain 1 | 0.02421502 | 0.00981196 | 59.48% | 0.00003245 |
| 3 | 32 | Gaussian, passive double-integrator, KP=6, KD=1 | 0.02421502 | 0.00980234 | 59.52% | 0.00197482 |
| 4 | 16 | Gaussian, unicycle, gain 3 | 0.04407952 | 0.01887103 | 57.19% | 0.00000392 |
| 5 | 32 | Elliptical ring, gain 1, k=500 | 0.03711159 | 0.00202879 | 94.53% | 0.00146807 |
| 6 | 32 | Elliptical disk, gain 1, k=500, ell=10 | 0.01882858 | 0.00317362 | 83.14% | 0.00023210 |

All five reconstructions reduced the cost monotonically at the one-second scoring
cadence. The first low-order quadrature attempt for Fig. 5 showed nonmonotonic
cost and residual 0.0192. The retained refined result uses 28-point Gauss-Legendre
quadrature per integration direction and 48-point reference quadrature, instead
of 12 and 22 respectively, and runs 700 rather than 500 s. Its mean ellipse
implicit error was 0.002096 and largest angular gap 0.23196 rad (13.29 degrees),
versus ideal 2*pi/32 = 0.19635 rad. All 32 disk agents ended inside the designated
ellipse. The second-order energy declined from 0.04502926 to 0.01822816;
the two dynamics landed at Gaussian objective values within 0.10% of each other.
The wheeled model uses the paper's heading/velocity symmetry to accommodate
WaspNest's nonnegative commanded speed; delta=0.5 s is a reconstruction choice.

Section IV's asynchronous algorithms are not given numerical experiments in the
paper. Two extra policy-level approximations exercise their schedules, mass or
centroid control and radius certificate. Algorithm I uses reliable WaspNest
broadcasts with one-tick latency and local range filtering rather than actual
variable-radius request/reply radio. Algorithm II detects active Voronoi
neighbors from successive observations. In 12-agent runs the two costs decreased
51.19% and 52.97%; II processed 12,946 recomputation events. I had not converged
at 600 s (max centroid residual 0.0573), whereas II had residual 0.000770 at
300 s. These are illustrative implementation tests, not exact reproductions
of the paper's asynchronous protocols or proofs.

## Marshall, Broucke & Francis (2004)

[Formations of Vehicles in Cyclic Pursuit](https://www.control.utoronto.ca/~broucke/Webpapers/MarBroFra-TAC49-11-2004.pdf),
IEEE Transactions on Automatic Control 49(11), 1963–1974.
The 2004 conference version explicitly identifies speed 1 and gain 4 for the
seven-vehicle examples. The five-vehicle example uses gain 3 and unit speed.
The wheel's relative-neighbor API supplies only each robot's successor bearing.

* Linear pursuit, Theorem 4: six cases (5, 7, 16 vehicles, two steps).
  Fourier eigenmode solution for the exact discrete update matched each simulated
  trajectory with maximum absolute error 9.52e-14 m; the centroid remained fixed.
* Fig. 3: five independently randomized starts, three reached a pentagon.
  Two did not settle into a generalized regular polygon under the scoring
  criterion. Retain all five.
* Figs. 7 and 8: eight independently randomized seven-vehicle starts; four
  formed a heptagon, one formed a seven-pointed star, three did not settle.
  Four additional perturbed starts (two per intended attractor) all settled.
  Correct polygon formation was scored on both radius and successor bearing over
  the last 5 s. The paper gives illustrative trajectories, not a random-start
  success rate or the original seed/poses.
* Continuous analytical orbit radius is n*s/(k*pi*d). WaspNest's old-heading
  fixed-step update has corrected angular velocity k*pi*d/n/(1+k*dt/2),
  and exact discrete radius s*dt/(2*sin(omega*dt/2)).

| Figure | n/d | Continuous radius (m) | WaspNest, 0.01 s (m) |
|---|---|---:|---:|
| 3 | 5/1 | 0.53051648 | 0.53848196 |
| 7 | 7/1 | 0.55704230 | 0.56819048 |
| 8 | 7/2 | 0.27852115 | 0.28410624 |

The discrete predictions match the settled orbit radii to floating-point
precision. The continuous differences are first-order time discretization, not
hardware errors.

### Stability table (Theorem 7, Corollaries 5–7, Table I)

A complete numerical sweep of every defined polygon with n=2…60 and d=1…8
(only d<n) produced **444/444 matching stability classifications**, 214 stable
and 230 unstable. For each case the simulator's one-step Jacobian was obtained
using centered differences of actual WaspNest steps at the rotating discrete
equilibrium. Rotating into each agent's radial/tangent frame produces the
paper's block-circulant structure; only the self and successor 3x3 blocks are
measured, with the full spectrum recovered using Fourier modes. Three rigid
translation/rotation modes are removed. An independent continuous analytical
linearization also matched all 444 labels. The maximum one-step equilibrium
residual was 1.33e-15. No non-WaspNest motion engine was used.

| Boundary | Theory | WaspNest growth rate, dt=5 microseconds (1/s) |
|---|---|---:|
| 9/3 | unstable | +7.45047e-4 |
| 10/3 | stable | negative |
| 20/4 | unstable | +4.72564e-6 |
| 21/4 | stable | negative |
| 53/5 | unstable | +5.37215e-7 |
| 54/5 | stable | -7.30889e-6 |

Boundary classifications at dt=0.005 and 0.0005 s included false stability,
especially for 20/4 and 53/5; these results are retained, not omitted. A finer
5-microsecond step recovers the paper classifications. The stability check is a
local linearization, not a claim that arbitrary initial conditions converge or
that collision-free physical robots are modeled.

## Reproduction commands

From the package directory (Python 3.14 on this run with NumPy, Numba and
Matplotlib installed):

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
python -B docs/marshall_full_replication.py --output build/marshall-full-results.json
python -B docs/marshall_full_replication.py --part stability --fine --output build/marshall-stability-refined.json
python -B docs/marshall_full_replication.py --part table --output build/marshall-stability-table.json
python -B docs/cortes_full_replication.py --output build/cortes-full-results.json
python -B docs/cortes_full_replication.py --figure 5 --quad 28 --reference-quad 48 --horizon 700 --output build/cortes-ellipse-refined.json
python -B docs/plot_full_replications.py
```

The scripts check the wheel SHA-256 before/after and store the result with all
outputs. Figures generated under build/full-replication-figures/ include the five
coverage initial/trajectory/final configurations, three pursuit trajectory
examples, coverage cost histories and the 444-case stability classification.
The raw traces and all attempted excursions, including nonsettling and
coarse-step failures, are retained in JSON. Nothing has been published to the
website.
