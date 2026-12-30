"""Independent, paired trials and reproducible exports."""
from collections.abc import Callable, Mapping
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from copy import deepcopy
from random import Random
import csv
from dataclasses import asdict, dataclass, fields, field
import functools
import hashlib
import importlib.metadata
import inspect
import logging
import math
import json
import multiprocessing
import os
import pickle
from pathlib import Path
import platform
import subprocess
import sys

from ._util import is_int, is_real, json_default
from ._version import VERSION
from .models import AgentState, Bearing, BearingHit, Detection, Message, PositionFix, Scenario
from .simulation import MetricFactory, MissionFactory, PolicyFactory, Simulation, Snapshot, all_found, stream_seed

ScenarioFactory = Callable[[Random], Scenario]


def _process_payload(experiment):
    """Serialize once per pool, including local factories if cloudpickle is installed."""
    try:
        import cloudpickle
    except ImportError:
        return pickle.dumps(experiment)
    return cloudpickle.dumps(experiment)


def _importable_main():
    """Spawn needs a real script/module, rather than stdin or an interactive shell."""
    main = sys.modules.get("__main__")
    filename = getattr(main, "__file__", None)
    return bool(filename and Path(filename).is_file())


# Each spawned process owns its own copy. Threads never use this variable.
_process_experiment = None


def _init_trial_worker(payload):
    global _process_experiment
    _process_experiment = pickle.loads(payload)


def _process_trial(job, replay, on_error):
    return _process_experiment._run_seed(job, replay, on_error, isolate=True)


def _ordered_jobs(executor, run, jobs, workers):
    """Keep a bounded queue of seeds in flight and yield them in input order."""
    jobs = iter(jobs)
    pending = {}
    completed = {}
    next_index = 0

    def submit_next():
        job = next(jobs, None)
        if job is not None:
            pending[executor.submit(run, job)] = job[0]

    try:
        for _ in range(2 * workers):
            submit_next()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                index = pending.pop(future)
                completed[index] = future
                submit_next()  # a slow earlier seed must not leave other workers idle
            while next_index in completed:
                yield completed.pop(next_index).result()
                next_index += 1
    finally:
        # On failure, don't start the rest of the batch. Let active jobs finish.
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


def _brief(value):
    """Describe a bound callback argument without relying on object addresses."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return repr(value)
    return f"<{type(value).__qualname__}>"


def _identity(factory):
    """Identify a callback, including bound arguments for partials."""
    if isinstance(factory, functools.partial):
        bound = [_brief(a) for a in factory.args]
        bound += [f"{k}={_brief(v)}" for k, v in sorted((factory.keywords or {}).items())]
        return f"{_identity(factory.func)}[partial: {', '.join(bound)}]"
    return (f"{getattr(factory, '__module__', type(factory).__module__)}:"
            f"{getattr(factory, '__qualname__', type(factory).__qualname__)}")


def _source_hash(factory):
    """Fingerprint available callback source for experiment provenance."""
    while isinstance(factory, functools.partial):
        factory = factory.func
    for target in (factory, type(factory)):
        try:
            return hashlib.sha256(inspect.getsource(target).encode("utf-8")).hexdigest()[:16]
        except (OSError, TypeError):
            continue
    return None


def _dependencies():
    """Installed versions of optional numeric dependencies (None when absent)."""
    found = {}
    for name in ("numpy", "scipy"):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = None
    return found


def _git_commit():
    """Best-effort commit hash of the checkout containing this package, else None."""
    # An installed wheel inside a venv can sit under an unrelated Git checkout.
    # Only attempt discovery from a source tree, not from site-packages.
    if not (Path(__file__).resolve().parent.parent / "pyproject.toml").is_file():
        return None
    try:
        done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent,
                              capture_output=True, text=True, timeout=2, check=True)
        return done.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass(frozen=True, slots=True)
class Trial:
    """One policy outcome. success reflects the last tick, first_success_s the first successful tick."""
    policy: str
    index: int
    seed: int
    termination: str
    success: bool
    elapsed_s: float
    first_detection_s: float | None
    detected: tuple[str, ...]
    sensor_seconds: float
    agent_scan_seconds: tuple[tuple[str, float], ...]
    contact_count: int
    sent_count: int
    received_count: int
    metrics: dict[str, float | None] = field(default_factory=dict)
    false_alarm_count: int = 0
    first_success_s: float | None = None
    detection_times: tuple[tuple[str, float], ...] = ()
    sent_bytes: int = 0
    received_bytes: int = 0
    dropped_bandwidth_count: int = 0

    @property
    def error_type(self) -> str | None:
        """Exception name recorded for a failed execution, if any."""
        return self.termination.partition(":")[2] if self.termination.startswith("error:") else None


@dataclass(frozen=True, slots=True)
class Replay:
    """Recorded snapshots for one policy and trial, starting at step zero."""
    policy: str
    index: int
    snapshots: tuple[Snapshot, ...]


def _write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False,
                               default=json_default)+"\n", encoding="utf-8")


def _trial_from_row(row):
    """Read a trial row, including exports that predate newer columns."""
    def optional(key):
        value = row.get(key)
        return None if value in (None, "") else float(value)

    return Trial(
        row["policy"], int(row["index"]), int(row["seed"]), row["termination"],
        row["success"] == "True", float(row["elapsed_s"]), optional("first_detection_s"),
        tuple(json.loads(row["detected"])), float(row["sensor_seconds"]),
        tuple((k, float(v)) for k, v in json.loads(row["agent_scan_seconds"]).items()),
        int(row["contact_count"]), int(row["sent_count"]), int(row["received_count"]),
        json.loads(row.get("metrics") or "{}"), int(row.get("false_alarm_count") or 0),
        optional("first_success_s"),
        tuple((k, float(v)) for k, v in json.loads(row.get("detection_times") or "{}").items()),
        int(row.get("sent_bytes") or 0), int(row.get("received_bytes") or 0),
        int(row.get("dropped_bandwidth_count") or 0))


def _snapshot_from_row(row):
    """Rebuild a Snapshot from one replay.jsonl record (JSON turned tuples into lists)."""
    def poses(items):
        return tuple(AgentState(**a) for a in items)
    return Snapshot(
        row["step"], row["time_s"], poses(row["agents"]),
        detections=tuple((i, tuple(Detection(**d) for d in hits)) for i, hits in row["detections"]),
        scanning=tuple(row["scanning"]),
        collisions=tuple(tuple(c) for c in row["collisions"]),
        object_positions=tuple(tuple(position) for position in row["object_positions"]),
        reports=tuple((i, v) for i, v in row["reports"]),
        attempts=tuple(tuple(a) for a in row["attempts"]),
        delivered=tuple(tuple(d) for d in row["delivered"]),
        bearing_hits=tuple((i, tuple(BearingHit(Bearing(**h["measurement"]), h["object_id"])
                                     for h in hits)) for i, hits in row["bearing_hits"]),
        pose_estimates=poses(row["pose_estimates"]),
        fixes=tuple((i, PositionFix(**f)) for i, f in row["fixes"]),
        neighbor_radii=tuple((i, r) for i, r in row.get("neighbor_radii", ())),
        transmissions=tuple(Message(**m) for m in row.get("transmissions", ())),
        delivered_messages=tuple((i, Message(**m)) for i, m in row.get("delivered_messages", ())),
        deleted_agents=tuple(row.get("deleted_agents", ())),
        removed_agent_states=poses(row.get("removed_agent_states", ())),
        spawned_agents=tuple(row.get("spawned_agents", ())))


@dataclass(frozen=True, slots=True)
class Results:
    """Experiment manifest, outcomes, and optional replays."""
    manifest: dict
    trials: tuple[Trial, ...]
    replays: tuple[Replay, ...] = ()

    def error_summary(self) -> dict[str, dict[str, int]]:
        """Count recorded errors by exception type and by policy."""
        by_exception, by_policy = {}, {}
        for trial in self.trials:
            kind = trial.error_type
            if kind is not None:
                by_exception[kind] = by_exception.get(kind, 0) + 1
                by_policy[trial.policy] = by_policy.get(trial.policy, 0) + 1
        return {"by_exception": by_exception, "by_policy": by_policy}

    def export(self, directory: str | Path) -> Path:
        """Write the manifest, trial CSV, and optional replay to an empty directory."""
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        if any(path.iterdir()):
            raise FileExistsError(f"choose a new or empty results directory: {path}")
        _write_json(path / "manifest.json", self.manifest)
        with (path / "trials.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=[f.name for f in fields(Trial)])
            writer.writeheader()
            for trial in self.trials:
                data = asdict(trial)
                data["detected"] = json.dumps(trial.detected)
                data["agent_scan_seconds"] = json.dumps(dict(trial.agent_scan_seconds))
                data["detection_times"] = json.dumps(dict(trial.detection_times))
                data["metrics"] = json.dumps(trial.metrics, sort_keys=True, allow_nan=False,
                                             default=json_default)
                writer.writerow(data)
        if self.replays:
            with (path / "replay.jsonl").open("w", encoding="utf-8") as handle:
                for replay in self.replays:
                    for snap in replay.snapshots:
                        row = {"policy": replay.policy, "trial": replay.index, **asdict(snap)}
                        handle.write(json.dumps(row, sort_keys=True, allow_nan=False,
                                                default=json_default)+"\n")
        return path

    @classmethod
    def load(cls, directory: str | Path) -> "Results":
        """Read an exported results directory, including older formats."""
        path = Path(directory)
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        with (path / "trials.csv").open(newline="", encoding="utf-8") as handle:
            trials = tuple(_trial_from_row(row) for row in csv.DictReader(handle))
        replays = []
        replay_file = path / "replay.jsonl"
        if replay_file.exists():
            grouped = {}
            with replay_file.open(encoding="utf-8") as handle:
                for line in handle:
                    row = json.loads(line)
                    grouped.setdefault((row["policy"], row["trial"]), []).append(_snapshot_from_row(row))
            replays = [Replay(p, i, tuple(s)) for (p, i), s in grouped.items()]
        return cls(manifest, trials, tuple(replays))


class Experiment:
    """Run policy comparisons with one scenario and simulation seed per trial index."""
    def __init__(self, scenario: Scenario | ScenarioFactory, policies: Mapping[str, PolicyFactory],
                 seed: int = 0, *, policy_parameters: Mapping | None = None,
                 mission: MissionFactory = all_found,
                 metrics: Mapping[str, MetricFactory] | None = None):
        self.mission = mission
        if not isinstance(scenario, Scenario) and not callable(scenario):
            raise TypeError("expected a Scenario or a scenario factory")
        self.metrics = dict(metrics or {})
        if any(not isinstance(k, str) or not k.strip() or not callable(v)
               for k, v in self.metrics.items()):
            raise ValueError("metrics must be named factories")
        if not policies or any(not isinstance(k, str) or not k.strip() or not callable(v)
                               for k, v in policies.items()):
            raise ValueError("provide a nonempty mapping of named policy factories")
        if not is_int(seed):
            raise ValueError("master seed must be an integer")
        self.scenario, self.policies, self.seed = scenario, dict(sorted(policies.items())), int(seed)
        parameters = {} if policy_parameters is None else dict(policy_parameters)
        if parameters.keys() - self.policies.keys():
            raise ValueError("policy_parameters keys must name registered policies")
        self.policy_parameters = json.loads(json.dumps(parameters, allow_nan=False, default=json_default))

    def run(self, trials: int = 1, *, replay: bool = False, on_error: str = "raise",
            workers: int | None = 1, backend: str = "auto") -> Results:
        """Run each policy with the same scenario and seed per trial.

        replay=True records the initial state and completed snapshots.
        on_error='record' retains failed policy trials. Scenario factory errors propagate.
        Runs with at least 1000 trial indices log a warning when on_error='raise'.

        workers=1 preserves serial execution; None selects available CPU cores.
        Each parallel job owns one trial index (all its paired policies).
        backend='auto' prefers processes for CPU-bound work and warns before
        falling back to threads for interactive or unserializable callbacks.
        Specify 'process' or 'thread' to explicitly select a backend.
        Factories must keep run-specific state local and use the supplied RNG.
        """
        if not is_int(trials) or trials <= 0:
            raise ValueError("trials must be a positive integer")
        if workers is not None and (not is_int(workers) or workers <= 0):
            raise ValueError("workers must be a positive integer or None (automatic)")
        if backend not in ("auto", "process", "thread"):
            raise ValueError("backend must be 'auto', 'process' or 'thread'")
        if on_error not in ("raise", "record"):
            raise ValueError("on_error must be 'raise' or 'record'")
        if on_error == "raise" and trials >= 1000:
            logging.getLogger(__name__).warning(
                "Running %d trials with on_error='raise'; a policy trial error will abort the batch.", trials)
        manifest = self._manifest(int(trials), replay, on_error)
        available_cpus = getattr(os, "process_cpu_count", os.cpu_count)() or 1
        count = min(int(trials), available_cpus if workers is None else int(workers))
        selected, payload = self._select_backend(count, backend)
        if selected == "process" and sys.platform == "win32":
            count = min(count, 61)  # ProcessPoolExecutor's Windows worker limit.
        manifest["execution"] = {"backend": selected, "workers": count}

        jobs = enumerate(manifest["trial_seeds"])
        if selected == "serial":
            outcomes = (self._run_seed(job, replay, on_error) for job in jobs)
        elif selected == "process":
            # Spawn on every platform: never inherit a parent's RNG or native-library
            # thread state through fork. Send the experiment once per worker.
            executor = ProcessPoolExecutor(max_workers=count, mp_context=multiprocessing.get_context("spawn"),
                                           initializer=_init_trial_worker, initargs=(payload,))
            run = functools.partial(_process_trial, replay=replay, on_error=on_error)
            outcomes = _ordered_jobs(executor, run, jobs, count)
        else:
            executor = ThreadPoolExecutor(max_workers=count, thread_name_prefix="waspnest")
            run = functools.partial(self._run_seed, replay=replay, on_error=on_error, isolate=True)
            outcomes = _ordered_jobs(executor, run, jobs, count)

        # Workers never edit the shared manifest or write output files. Merge only
        # in the parent, in the original index/policy order, regardless of timing.
        rows, replays = [], []
        for scenario_data, seed_rows, seed_replays, errors in outcomes:
            if scenario_data is not None:
                manifest["trial_scenarios"].append(scenario_data)
            rows.extend(seed_rows)
            replays.extend(seed_replays)
            manifest["errors"].extend(errors)
        return Results(manifest, tuple(rows), tuple(replays))

    def _select_backend(self, count, backend):
        if count == 1:
            return "serial", None
        if backend == "thread":
            return "thread", None
        reason = None
        if not _importable_main():
            reason = "process workers require an importable Python script with an if __name__ == '__main__' guard"
        else:
            try:
                return "process", _process_payload(self)
            except Exception as exc:
                reason = (f"could not serialize the experiment ({type(exc).__name__}: {exc}); "
                          "use module-level factories or install waspnest[parallel] for local callbacks")
        if backend == "process":
            raise ValueError(f"Cannot start process workers: {reason}. Use backend='thread' instead.")
        logging.getLogger(__name__).warning("Using thread workers instead of processes: %s", reason)
        return "thread", None

    def _run_seed(self, job, replay, on_error, *, isolate=False):
        """Evaluate every policy against one seed; return a self-contained result."""
        index, seed = job
        scenario = self.scenario
        scenario_data = None
        if not isinstance(scenario, Scenario):
            scenario = scenario(Random(stream_seed(seed, "scenario")))
            if not isinstance(scenario, Scenario):
                raise TypeError("scenario factory must return a Scenario")
            scenario_data = scenario.to_dict()
        rows, replays, errors = [], [], []
        for name, factory in self.policies.items():
            trial, frames = self._run_policy(scenario, factory, seed, name, index,
                                             replay, on_error, errors, isolate=isolate)
            rows.append(trial)
            if replay:
                replays.append(Replay(name, index, tuple(frames)))
        return scenario_data, rows, replays, errors

    def _manifest(self, trials, replay, on_error):
        manifest = {
            "manifest_version": 2, "waspnest_version": VERSION,
            "swarmbench_version": VERSION,  # Legacy schema 2 readers.
            "mission": _identity(self.mission),
            "metrics": {k: _identity(v) for k, v in self.metrics.items()},
            "python": platform.python_version(), "implementation": platform.python_implementation(),
            "dependencies": _dependencies(), "git_commit": _git_commit(),
            "units": {"length": "m", "time": "s", "angle": "rad"},
            "scenario": self.scenario.to_dict() if isinstance(self.scenario, Scenario) else None,
            "master_seed": self.seed,
            "trial_seeds": [stream_seed(self.seed, "trial", str(i)) for i in range(trials)],
            "policies": {
                k: {"factory": _identity(v),
                    "parameters": self.policy_parameters.get(k)}
                for k, v in self.policies.items()
            },
            "callback_sources": {
                "mission": _source_hash(self.mission),
                "metrics": {k: _source_hash(v) for k, v in self.metrics.items()},
                "policies": {k: _source_hash(v) for k, v in self.policies.items()},
                "scenario_factory": (None if isinstance(self.scenario, Scenario)
                                     else _source_hash(self.scenario)),
            },
            "replay": replay, "on_error": on_error, "errors": [],
        }
        if not isinstance(self.scenario, Scenario):
            manifest["scenario_factory"] = _identity(self.scenario)
            manifest["trial_scenarios"] = []
        return manifest

    def _run_policy(self, scenario, factory, seed, name, index, replay, on_error, errors, *, isolate=False):
        """Run one policy and retain completed replay frames if a trial fails."""
        simulation = None
        frames = []
        values = {}
        error = None
        try:
            # Scenario is frozen, but custom models and field rasters may be
            # mutable. Each parallel policy receives its own private copy.
            if isolate:
                scenario = deepcopy(scenario)
            simulation = Simulation(scenario, factory, seed, mission=self.mission)
            if replay:
                frames.append(simulation.snapshot)
            observers = {key: build(simulation.scenario) for key, build in self.metrics.items()}
            while simulation.termination is None:
                previous = simulation.snapshot
                frame = simulation.step()
                for key, observe in observers.items():
                    value = observe(previous, frame, simulation.termination is not None)
                    if value is not None:
                        if not is_real(value) or not math.isfinite(value):
                            raise ValueError(f"metric {key!r} must return a finite number or None")
                        if type(value) not in (int, float):
                            value = float(value)
                    values[key] = value
                if replay:
                    frames.append(frame)
        except Exception as exc:
            if on_error == "raise":
                raise
            error = exc
            errors.append({"policy": name, "trial": index, "error": f"{type(exc).__name__}: {exc}"})
        metrics = {key: values.get(key) for key in self.metrics}
        return self._trial(name, index, seed, scenario, simulation, metrics, error), frames

    @staticmethod
    def _trial(name, index, seed, scenario, sim, values, error):
        error_reason = f"error:{type(error).__name__}" if error is not None else None
        if sim is None:
            return Trial(
                policy=name, index=index, seed=seed, termination=error_reason,
                success=False, elapsed_s=0.0, first_detection_s=None, detected=(),
                sensor_seconds=0.0, agent_scan_seconds=(), contact_count=0,
                sent_count=0, received_count=0, metrics=values,
            )

        # A failed run can still have accumulated observations and channel counters.
        scan_seconds = tuple(
            (agent_id, ticks * scenario.dt) for agent_id, ticks in sim.scan_ticks.items()
        )
        return Trial(
            policy=name,
            index=index,
            seed=seed,
            termination=error_reason or sim.termination,
            success=error is None and sim.success,
            elapsed_s=sim.step_index * scenario.dt,
            first_detection_s=sim.first_detection_s,
            detected=tuple(sorted(sim.detected)),
            sensor_seconds=sum(seconds for _, seconds in scan_seconds),
            agent_scan_seconds=scan_seconds,
            contact_count=sim.contact_count,
            sent_count=sim.sent_count,
            received_count=sim.received_count,
            metrics=values,
            false_alarm_count=sim.false_alarm_count,
            first_success_s=sim.first_success_s,
            detection_times=tuple(sorted(sim.first_seen.items())),
            sent_bytes=sim.sent_bytes,
            received_bytes=sim.received_bytes,
            dropped_bandwidth_count=sim.dropped_bandwidth_count,
        )


def sweep(scenarios: Mapping[str, Scenario | ScenarioFactory], policies: Mapping[str, PolicyFactory], *,
          trials: int, seed: int = 0, replay: bool = False,
          policy_parameters: Mapping | None = None, mission: MissionFactory = all_found,
          metrics: Mapping[str, MetricFactory] | None = None,
          on_error: str = "raise", workers: int | None = 1, backend: str = "auto") -> dict[str, Results]:
    """Run named scenarios in sorted order, parallelizing seeds within each scenario."""
    return {name: Experiment(scenario, policies, seed, policy_parameters=policy_parameters,
                             mission=mission, metrics=metrics)
            .run(trials, replay=replay, on_error=on_error, workers=workers, backend=backend)
            for name, scenario in sorted(scenarios.items())}
