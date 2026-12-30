"""Ready-made evaluator metrics. Each function returns a
MetricFactory for Experiment(metrics={...}); metrics see ground truth, policies do not."""
from functools import partial

from ._fixes import FixHistory
from ._geometry import distance, wrap
from .models import _number
from .network import DelaunayGraph, LocalDelaunay, _mode_arcs
from .simulation import MetricFactory


def graph_discrepancy() -> MetricFactory:
    """Fraction of pre-move local arcs absent from the range-filtered global mesh.

    Pool arcs over ticks. The global comparison uses the same per-agent radii,
    direction mode and optional scenario range limit. With no local arcs the
    fraction is zero.
    """
    return _graph_discrepancy


def _graph_discrepancy(scenario):
    topology = scenario.neighbor_topology
    if not isinstance(topology, LocalDelaunay):
        raise ValueError("graph_discrepancy requires a LocalDelaunay neighbor topology")
    global_graph = DelaunayGraph()
    default_radius = scenario.neighbor_radius_m
    unmatched_arc_count = local_arc_count = 0

    def metric(previous, current, final):
        nonlocal unmatched_arc_count, local_arc_count
        agents = previous.agents
        local_arcs, radii = topology._selection(agents, previous.step)
        states = {agent.id: agent for agent in agents}
        effective = dict(previous.neighbor_radii)

        def within(sender, length):
            limit = effective.get(sender, default_radius)
            return limit is None or length <= limit

        local_arcs = {(sender, recipient) for sender, recipient in local_arcs
                      if within(sender, distance(states[sender], states[recipient]))}
        if local_arcs:
            global_arcs = set()
            for sender, recipient in global_graph.edges(agents, previous.step):
                length = distance(states[sender], states[recipient])
                if length <= radii[sender]:
                    global_arcs.add((sender, recipient))
            comparable_arcs = {(sender, recipient) for sender, recipient in _mode_arcs(global_arcs, topology.mode)
                               if within(sender, distance(states[sender], states[recipient]))}
            unmatched_arc_count += len(local_arcs - comparable_arcs)
            local_arc_count += len(local_arcs)
        return unmatched_arc_count / local_arc_count if local_arc_count else 0.0

    return metric


def _missing_value(missing, penalty_value):
    if missing not in ("none", "zero", "penalty"):
        raise ValueError("missing must be 'none', 'zero' or 'penalty'")
    if missing == "penalty":
        _number(penalty_value, "penalty_value")
        return float(penalty_value)
    if penalty_value is not None:
        raise ValueError("penalty_value requires missing='penalty'")
    return 0.0 if missing == "zero" else None


def fix_error(statistic: str = "mean", *, gate_m: float | None = None,
              missing: str = "none", penalty_value: float | None = None) -> MetricFactory:
    """Summarize distances to the nearest object in metres.

    With a gate, interpolate truth to the measurement time and keep fixes
    within the gate. Without a gate, preserve scoring at the nearest recorded
    tick. Use missing to choose None, zero or an explicit penalty when no fix
    contributes to the statistic.
    """
    if statistic not in ("mean", "max", "last"):
        raise ValueError("statistic must be 'mean', 'max' or 'last'")
    if gate_m is not None:
        _number(gate_m, "fix distance gate", low=0)
    return partial(_fix_error, statistic=statistic, gate_m=None if gate_m is None else float(gate_m),
                   missing_value=_missing_value(missing, penalty_value))


def _fix_error(scenario, *, statistic, gate_m, missing_value):
    history = FixHistory(scenario.dt)
    count = 0
    total = maximum = 0.0
    latest = None

    def metric(previous, current, final):
        nonlocal count, total, maximum, latest
        for match in history.matches(previous, current, interpolate_truth=gate_m is not None):
            if match is None:
                continue
            error_m, _ = match
            if gate_m is not None and error_m > gate_m:
                continue
            count += 1
            total += error_m
            maximum = max(maximum, error_m)
            latest = error_m
        if not count:
            return missing_value
        if statistic == "mean":
            return total / count
        return maximum if statistic == "max" else latest

    return metric


def ghost_fix_rate(gate_m: float, *, missing: str = "none", penalty_value: float | None = None) -> MetricFactory:
    """Fraction of reported fixes with no true object within the gate at measurement time."""
    _number(gate_m, "fix distance gate", low=0)
    return partial(_ghost_fix_rate, gate_m=float(gate_m), missing_value=_missing_value(missing, penalty_value))


def _ghost_fix_rate(scenario, *, gate_m, missing_value):
    history = FixHistory(scenario.dt)
    count = ghosts = 0

    def metric(previous, current, final):
        nonlocal count, ghosts
        for match in history.matches(previous, current):
            count += 1
            if match is None or match[0] > gate_m:
                ghosts += 1
        return ghosts / count if count else missing_value

    return metric


def localized_fraction(tol_m: float, *, missing: str = "none", penalty_value: float | None = None) -> MetricFactory:
    """Fraction of objects with at least one fix within tolerance of measurement-time truth."""
    _number(tol_m, "localization tolerance", low=0)
    return partial(_localized_fraction, tol_m=float(tol_m), missing_value=_missing_value(missing, penalty_value))


def _localized_fraction(scenario, *, tol_m, missing_value):
    history = FixHistory(scenario.dt)
    localized = set()

    def metric(previous, current, final):
        if not scenario.objects:
            return missing_value
        for match in history.matches(previous, current):
            if match is None:
                continue
            error_m, object_id = match
            if error_m <= tol_m:
                localized.add(object_id)
        return len(localized) / len(scenario.objects)

    return metric


def pose_error(statistic: str = "final", *, component: str = "position") -> MetricFactory:
    """Summarize mean per-agent position, wrapped heading, or pitch error over ticks. Distances are metres and angles are radians."""
    if statistic not in ("final", "time_mean", "max"):
        raise ValueError("statistic must be 'final', 'time_mean' or 'max'")
    if component not in ("position", "heading", "pitch"):
        raise ValueError("component must be 'position', 'heading', or 'pitch'")

    return partial(_pose_error, statistic=statistic, component=component)


def _pose_error(scenario, *, statistic, component):
    tick_count = 0
    total = maximum = 0.0

    def metric(previous, current, final):
        nonlocal tick_count, total, maximum
        estimates = {e.id: e for e in current.pose_estimates}
        errors = []
        for agent in current.agents:
            guess = estimates.get(agent.id, agent)
            if component == "position":
                errors.append(distance(agent, guess))
            elif component == "pitch":
                errors.append(abs(guess.pitch - agent.pitch))
            else:
                errors.append(abs(wrap(guess.heading - agent.heading)))
        if not errors:
            # No surviving agents: preserve the last defined aggregate.
            if not tick_count or statistic == "final":
                return None
            return total / tick_count if statistic == "time_mean" else maximum
        tick_mean = sum(errors) / len(errors)
        tick_count += 1
        total += tick_mean
        maximum = max(maximum, tick_mean)
        if statistic == "time_mean":
            return total / tick_count
        return maximum if statistic == "max" else tick_mean
    return metric
