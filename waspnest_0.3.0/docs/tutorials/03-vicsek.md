# 3. The Vicsek model: local alignment and noise

**Goal:** measure how stochastic angular perturbations change the order of a flock whose particles share a constant speed.

## Run it

Download [vicsek.py](vicsek.py) and [plot_tutorial.py](plot_tutorial.py).

```bash
python -m pip install waspnest==0.2.0
python vicsek.py --seed 7 --noise 0.3 --output vicsek-low
python vicsek.py --seed 7 --noise 6.0 --output vicsek-high
python plot_tutorial.py vicsek-low
python plot_tutorial.py vicsek-high
```

| Low angular noise | High angular noise |
| --- | --- |
| ![Low noise run](figures/vicsek.svg) | ![High noise run](figures/vicsek_high_noise.svg) |

## The local rule

Each tick, a particle takes the circular mean of its neighbors' headings (including its own), then adds a uniform angular error. Unlike Boids, this model contains no cohesion or explicit separation term.

```python
headings = [obs.self_state.heading] + [p.heading for p in obs.neighbors]
mean = math.atan2(sum(math.sin(h) for h in headings),
                  sum(math.cos(h) for h in headings))
return wn.Action(speed=SPEED, heading=mean+rng.uniform(-noise/2, noise/2),
                 scan=False)
```

You cannot take a normal arithmetic mean of angles: +179 degrees and -179 degrees should average close to 180 degrees. The circular mean handles this wraparound.

The factory receives WaspNest's seeded per-agent random generator. Both runs share matching initial positions and orientations. The noise parameter is the full width of the uniform angular interval in radians, not its standard deviation.

## Read the result

Seed 7, 40 particles, 120 steps, WaspNest 0.2.0:

| Noise width (rad) | Initial polarization | Final polarization | Mean polarization over last 20 ticks |
| ---: | ---: | ---: | ---: |
| 0.3 | 0.0379 | 0.9967 | 0.9943 |
| 6.0 | 0.0379 | 0.2566 | 0.1429 |

One paired seed illustrates substantially more order at low noise. It does **not** estimate a transition point or establish critical exponents. Our finite cluster is initialized away from the boundaries of a large closed world, and runs use post-update headings for motion; the original paper studies a periodic system and a range of sizes, densities, and noises. This adaptation is not a Figure 2 reproduction.

**Source:** Tamás Vicsek et al. (1995), [Novel Type of Phase Transition in a System of Self-Driven Particles](https://doi.org/10.1103/PhysRevLett.75.1226), Physical Review Letters.

