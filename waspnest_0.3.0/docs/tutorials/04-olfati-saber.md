# 4. Olfati-Saber: spacing and velocity agreement

**Goal:** observe how distance-based interactions and velocity agreement reduce spacing errors among abstract particles close to an equilibrium. This follows the alpha-alpha interaction idea from Olfati-Saber's flocking theory, without a migration objective.

## Run it

Download [olfati_saber.py](olfati_saber.py) and [plot_tutorial.py](plot_tutorial.py).

```bash
python -m pip install waspnest==0.2.0
python olfati_saber.py --seed 7 --output olfati
python plot_tutorial.py olfati
```

![Local lattice and spacing-error curve](figures/olfati_saber.svg)

## What makes this different?

Instead of weighted Boids rules or averaging orientations, this example uses a smooth distance-dependent interaction and a velocity-agreement term. The original paper introduces a smooth sigma-norm, an action function and distance-weighted adjacency for these interactions. The accompanying code uses a symmetric action function, a fixed desired separation, and finite-difference relative velocities in a WaspNest policy. It initializes a small, perturbed triangular lattice and integrates the local update over time.

The sigma-norm reshapes distance smoothly; the bump weight reduces interactions to zero at the observation boundary. When two particles are below the desired distance, the interaction is repulsive; above it, within the observation radius, it is attractive.

WaspNest represents particles by pose and kinematic actions, so the tutorial uses a first-order numerical velocity update and reconstructs observed relative velocities from two samples. Its speed cap and sampled observations differ from the continuous-time double-integrator model. This is an illustrative alpha-alpha adaptation, not the paper's full flocking algorithms with group objectives or theoretical guarantees.

## Read the result

Seed 7, 12 particles, 240 steps, desired nearest-neighbor distance 4 m: mean absolute nearest-neighbor spacing error fell from **0.3973 m to 0.00058 m**. This is one deliberately near-equilibrium simulation on WaspNest 0.2.0, not evidence of general convergence. The metric checks only nearest-neighbor distance, not all pairwise distances or connectedness. The paper discusses fragmentation in its first algorithm, so it would be incorrect to claim that every possible initialization reaches one coherent flock.

**Source:** Reza Olfati-Saber (2006), [Flocking for Multi-Agent Dynamic Systems: Algorithms and Theory](https://doi.org/10.1109/TAC.2005.864190), IEEE Transactions on Automatic Control.

