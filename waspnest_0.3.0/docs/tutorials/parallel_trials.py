"""Run independent WaspNest seeds in parallel and optionally compare timings."""

import argparse
from time import perf_counter

from waspnest import Action, AgentState, Complete, Experiment, Scenario, World, summarize


def walk(agent_id, rng):
    def policy(observation):
        return Action(speed=rng.uniform(0.5, 2), heading=rng.uniform(-1, 1))
    return policy


def idle(agent_id, rng):
    return lambda observation: Action(speed=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--backend", choices=("auto", "thread", "process"), default="auto")
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--agents", type=int, default=12)
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()

    agents = tuple(AgentState(str(i), 30 + i % 10, 30 + i // 10) for i in range(args.agents))
    scenario = Scenario(World(100, 100), agents, steps=args.steps,
                        neighbor_topology=Complete(), neighbor_radius_m=10)
    experiment = Experiment(scenario, {"walk": walk, "idle": idle}, seed=42)

    if args.benchmark:
        start = perf_counter()
        serial = experiment.run(args.trials)
        serial_seconds = perf_counter() - start

    start = perf_counter()
    results = experiment.run(args.trials, workers=args.workers, backend=args.backend)
    parallel_seconds = perf_counter() - start

    print(f"{results.manifest['execution']}: {parallel_seconds:.2f} seconds")
    print(f"{len(results.trials)} policy trials completed.")
    if args.benchmark:
        assert serial.trials == results.trials, "Seed results changed with the worker count"
        print(f"Serial: {serial_seconds:.2f} seconds; speedup: {serial_seconds / parallel_seconds:.2f}x")
        print("Serial and parallel trial results match exactly.")
    else:
        print(summarize(results))


if __name__ == "__main__":
    main()
