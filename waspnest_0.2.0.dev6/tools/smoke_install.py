"""Run in a fresh virtual environment: python -I tools/smoke_install.py."""
from importlib.metadata import distribution
from pathlib import Path
from tempfile import TemporaryDirectory
import math
import sys

import waspnest as w


def main():
    metadata = distribution("waspnest")
    assert w.__version__ == metadata.version
    assert Path(w.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    assert all(hasattr(w, symbol) for symbol in w.__all__)
    assert metadata.metadata["License-Expression"] == "MIT"
    assert any(p.name == "LICENSE" for p in metadata.files)
    assert any(ep.name == "waspnest-viewer" for ep in metadata.entry_points)

    def walk(agent_id, rng):
        return lambda observation: w.Action(speed=2, heading=0)

    def idle(agent_id, rng):
        return lambda observation: w.Action(speed=0)

    scenario = w.Scenario(w.World(30, 20), (w.AgentState("a", 2, 3),),
                          (w.RescueObject("subject", 16, 3),), steps=6)
    experiment = w.Experiment(scenario, {"walk": walk, "idle": idle}, seed=7)
    results = experiment.run(3, replay=True)
    summary = w.summarize(results)
    assert summary["walk"]["success_rate"] == 1.0
    assert summary["idle"]["success_rate"] == 0.0
    assert results.manifest["waspnest_version"] == metadata.version
    assert results.manifest["git_commit"] is None
    assert results.trials == experiment.run(3, replay=True).trials
    with TemporaryDirectory() as directory:
        loaded = w.Results.load(results.export(directory))
        assert loaded.trials == results.trials
        assert loaded.replays == results.replays
        assert loaded.manifest == results.manifest

    spatial = w.Scenario(w.World3D(30, 20, 30),
                         (w.AgentState("a", 2, 3, z=4),), steps=2,
                         stop_on_all_found=False)
    simulation = w.Simulation(spatial, lambda agent_id, rng:
                              lambda obs: w.Action(speed=2, pitch=math.pi / 2))
    frame = simulation.step()
    assert math.isclose(frame.agents[0].z, 6)
    print(f"PASS: installed WaspNest {w.__version__} at {w.__file__}")


if __name__ == "__main__":
    main()
