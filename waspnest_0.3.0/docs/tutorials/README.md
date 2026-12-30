# Learn WaspNest

Start with four short tutorials on emergent collective motion, then explore static spatial data with scalar fields. The flocking scripts use WaspNest 0.2.0 (Python 3.10+) and only standard-library dependencies beyond the simulator. The scalar-field tutorial requires the development source instead of the published wheel.

```bash
python -m pip install waspnest==0.2.0
```

Download the scripts into one folder and run the command shown on each page. Each flocking run saves a new directory: `trajectory.csv` (agent poses at every time step) and `summary.json` (model, seed, settings, measured result, and WaspNest version). To draw the trajectories and metric curve, use `plot_tutorial.py` on the resulting directory; it requires no plotting dependencies. Its SVG opens in any browser. Choose a fresh output directory each time. The scalar-field example instead prints a heat map directly to the terminal.

| Tutorial | What you will learn | Example |
| --- | --- | --- |
| [01. Boids in 2D](01-boids-2d.md) | Policies, local neighbor observations and emergent alignment | [Python](boids_2d.py) |
| [02. Boids in 3D](02-boids-3d.md) | Three-dimensional orientation, pitch and spatial neighborhoods | [Python](boids_3d.py) |
| [03. Vicsek](03-vicsek.md) | Circular mean and the effect of noise on collective order | [Python](vicsek.py) |
| [04. Olfati-Saber](04-olfati-saber.md) | Distance potentials and velocity consensus near an equilibrium | [Python](olfati_saber.py) |
| [05. Scalar fields](05-scalar-fields.md) | Create, combine, sample, and display spatial values (development source) | [Python](scalar_field.py) |
| [06. Field superposition](06-field-superposition.md) | Automatic field interactions and custom field-owned rules (0.3.0 source) | [Python](field_superposition.py) |
| [07. Parallel experiments](07-parallel-trials.md) | Parallelize independent seeds without breaking paired comparisons (0.3.0 source) | [Python](parallel_trials.py) |
| [08. Inter-agent interactions](08-interagent-interactions.md) | Pairwise physical effects, contact laws, and agent deletion (0.3.0 source) | [Python](interagent_interactions.py) |

[Download the plotting script](plot_tutorial.py).

These are pedagogical simulations of abstract particles in unobstructed worlds. They are not flight-control models, physical experiments, formal proofs, or paper reproductions. No hardware interface, target objective, or real-world deployment is involved.

