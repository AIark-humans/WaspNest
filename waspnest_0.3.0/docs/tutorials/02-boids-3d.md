# 2. Boids in three dimensions

**Goal:** extend the same abstract flocking experiment to a spatial world. Complete [Boids in 2D](01-boids-2d.md) first.

## Run it

Download [boids_3d.py](boids_3d.py) and [plot_tutorial.py](plot_tutorial.py).

```bash
python -m pip install waspnest==0.2.0
python boids_3d.py --seed 7 --output boids3d
python plot_tutorial.py boids3d
```

Open `boids3d/trajectory.svg`. The top and side panels show the same 3D histories projected on two orthogonal planes.

![3D trajectories in top and side projections](figures/boids_3d.svg)

## What changes in WaspNest

Use `World3D(200, 200, 200)` and provide each `AgentState` an absolute `z` position, heading, and pitch. The neighborhood radius applies to the three-dimensional geometry. Each behavior now works on three components, so distance, separation, cohesion, and mean orientation all include the vertical dimension.

```python
def direction(a):
    return (math.cos(a.pitch)*math.cos(a.heading),
            math.cos(a.pitch)*math.sin(a.heading),
            math.sin(a.pitch))
```

A heading specifies the azimuth measured counterclockwise from +x, and pitch specifies inclination above the horizontal. The policy recombines the three behavioral vectors into a direction and expresses it as an abstract kinematic `Action`. No physical force, propulsion, or flight dynamics is modeled.

## Read the result

The three-component polarization is the magnitude of the mean orientation vector, so upward and downward headings contribute to the measure. Verified with WaspNest 0.2.0, seed 7: **0.366 initially, 0.9951 finally** for 24 particles after 120 ticks. The 3D random initial state is different from the 2D example, and this is not a controlled comparison of their performance.

Try a new seed to see how the projected trajectories vary. In the raw CSV, `z_m` and `pitch_rad` accompany each planar pose.

**Source:** Craig W. Reynolds (1987), [Flocks, Herds, and Schools: A Distributed Behavioral Model](https://red3d.com/cwr/papers/1987/boids.html). This is a transparent 3D adaptation of the preceding simplified example.

