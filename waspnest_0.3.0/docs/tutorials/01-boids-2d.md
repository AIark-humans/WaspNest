# 1. Boids in two dimensions

**Goal:** make 24 initially scattered particles align using local rules rather than a central decision maker. In this tutorial, WaspNest supplies the world, neighborhood sample, and synchronous simulation step; your Python policy decides what each particle does.

## Run it

Download [boids_2d.py](boids_2d.py) and [plot_tutorial.py](plot_tutorial.py).

```bash
python -m pip install waspnest==0.2.0
python boids_2d.py --seed 7 --output boids2d
python plot_tutorial.py boids2d
```

Open `boids2d/trajectory.svg` in a browser. The example takes only a few seconds on a typical computer.

![2D flock trajectory and polarization curve](figures/boids_2d.svg)

## How the model works

Reynolds' Boids describes flocking through three local behaviors: avoid crowding, move with neighbors, and stay near neighbors. Here, we use a deliberately simple weighted combination of separation, alignment and cohesion, while retaining the particle's current direction.

```python
desired = tuple(heading[k] + 1.6*alignment[k] + 0.3*cohesion[k]
                + 2.4*separation[k] for k in range(DIMENSION))
return wn.Action(speed=SPEED, heading=math.atan2(desired[1], desired[0]),
                 scan=False)
```

The full script handles a particle without neighbors and a zero-valued direction. The policy receives `obs.self_state` and `obs.neighbors`, sampled before each update. `Scenario` defines 24 particles, a 200 by 200 m planar world, a 0.2 s tick, and a 10 m observation radius. Setting `stop_on_all_found=False` allows a simulation without any objects to run for its full 120 steps. There is no central flocking controller.

## Read the result

Polarization is the magnitude of the mean unit heading vector; 0 represents cancelling directions and 1 represents identical headings. Verified with WaspNest 0.2.0 and seed 7: **0.101 initially, 0.99986 finally**. The trajectory illustrates one realization, not statistical performance. The separation term is a soft animation rule, not a guarantee against interparticle overlap.

Try another seed with a different output directory. Compare how much order emerges in that realization.

**Source:** Craig W. Reynolds (1987), [Flocks, Herds, and Schools: A Distributed Behavioral Model](https://red3d.com/cwr/papers/1987/boids.html), SIGGRAPH. A simplified model inspired by the three behavioral rules.

