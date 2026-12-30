# Parallel experiments

In WaspNest, a **trial index** identifies one independent random seed and one
scenario realization. If you compare two policies, both see the same realization
and simulation seed. Running them in separate workers would needlessly separate
that pair, so WaspNest schedules the entire trial index as a single job.

## 1. Run the same experiment with more workers

```python
from waspnest import Action, AgentState, Experiment, Scenario, World


def walk(agent_id, rng):
    # Every agent receives its own deterministic RNG.
    return lambda observation: Action(speed=rng.random(), heading=rng.uniform(-1, 1))


def idle(agent_id, rng):
    return lambda observation: Action(speed=0)


def main():
    scenario = Scenario(World(30, 30), (AgentState("a", 15, 15),), steps=100)
    experiment = Experiment(scenario, {"walk": walk, "idle": idle}, seed=42)

    results = experiment.run(300, workers=8)
    results.export("parallel-results")  # Use a new or empty directory.


if __name__ == "__main__":
    main()
```

Only `workers=8` is new. The existing `trials`, `replay`, `on_error`, `Results`,
analysis and export APIs work the same way. The main guard is required for
spawned process workers, especially on Windows; don't run a process-backed
experiment at module import time.

## 2. Pick the number and type of workers

| Call | What happens |
| --- | --- |
| `run(300)` | Serial, preserving the original behavior. |
| `run(300, workers=None)` | Automatically selects the available CPU count. |
| `run(300, workers=8)` | Up to eight workers; automatically prefers processes. |
| `run(300, workers=8, backend="process")` | Separate Python processes; useful for CPU-heavy pure-Python simulations. |
| `run(300, workers=8, backend="thread")` | Real threads, useful for interactive sessions and thread-safe callbacks. |

Worker counts are capped at the number of trial indices. Windows process pools
are also limited to 61 workers. If only one worker is needed, execution is
serial and no pool is started. In automatic mode, an interactive session or an
experiment that cannot be serialized falls back to threads with a warning.
The effective backend and worker count are recorded in
`results.manifest["execution"]`.

Module-level factory functions and `functools.partial` work with the standard
library process backend. For process workers that need local functions, lambdas,
or closures as factories, install the optional extra:

```sh
python -m pip install "waspnest[parallel]"
```

From the active development source, use `python -m pip install ".[parallel]"`.
The extra uses cloudpickle to serialize many local callbacks. Live resources
such as open file handles and locks may still be unsuitable. Use threads for
notebooks or the interactive Python console. Threads can be convenient, but the
GIL can limit CPU speedups in conventional CPython; processes bypass it.

## 3. Keep experiments independent

- Use the RNG supplied by the policy factory or scenario factory. Do not seed
  or draw from the process-wide `random` or NumPy global RNG in callbacks. If
  you need a NumPy generator, initialize it with `rng.getrandbits(64)`.
- Put counters, agent behavior, and metric state inside the callbacks returned
  by each factory. Factories must not depend on mutable shared globals, mutate
  shared closure variables, or rely on execution/completion order.
- Parallel simulations receive private copies of the scenario, including
  scalar-field grids and custom models that support copying. No worker writes
  to the results directory; exports happen in the parent after the run.
- Results are merged by trial index and then policy name, not by worker
  completion time. For deterministic callbacks, trial seeds, outcomes, metrics,
  and replay frames are identical to their serial equivalents. Only execution
  metadata differs.
- Each worker runs its assigned simulation normally. The simulator does not
  split agents or ticks across threads. Large replay recordings can consume
  substantial memory; omit `replay=True` for large statistical batches unless
  you actually need the frames.

`sweep(..., trials=300, workers=8)` parallelizes the seeds of each named scenario
using the same interface. It runs scenario groups in their usual sorted order
rather than starting nested worker pools. Avoid starting additional pools or
multi-threaded numerical libraries at full CPU capacity inside every worker.

## 4. Try the example and measure your own speedup

[parallel_trials.py](parallel_trials.py) is a complete runnable example.

```sh
python parallel_trials.py --trials 24 --workers 4 --benchmark
```

The benchmark compares a serial run with a parallel run using the same master
seed and checks their trial results for exact equality. Process startup and
serialization cost time; tiny experiments may be faster in serial. Speedup is
workload- and hardware-dependent.
