"""Reconstruct the three-robot flocking cases in Li, Wang, and Li (2024), Fig. 4."""

import argparse
import cmath
from itertools import combinations
import json
import math
from pathlib import Path
import sys


TARGET_SPACING = 10.0
SENSING_RADIUS = 25.0
MAX_SPEED = 2.0
HORIZON = 45.0
TAIL_SECONDS = 5.0
SPACING_TOLERANCE = 0.10

# Fig. 4 describes each layout by how many of its three edges exceed 2 d_u.
LAYOUTS = (
    (0j, 15 + 0j, 4 + 9j),
    (0j, 23 + 0j, 8 + 10j),
    (0j, 24 + 0j, 4 + 13j),
    (0j, 23 + 0j, 11 + 20j),
)


def goal_offset(first, second):
    """Compute the goal in compass-aligned coordinates centered on the observer."""
    baseline = second - first
    separation = abs(baseline)
    if max(abs(first), abs(second), separation) > 2 * TARGET_SPACING:
        return (first + second) / 3  # Eq. (3), when the robots must first cluster.

    if separation == 0:
        raise ValueError("Triangle formation requires distinct neighbor positions")
    midpoint = (first + second) / 2
    height = math.sqrt(max(0.0, TARGET_SPACING**2 - (separation / 2)**2))
    perpendicular = 1j * baseline / separation
    # Eq. (2): choose the nearer intersection of the neighbors' two circles.
    return min(midpoint + height * perpendicular, midpoint - height * perpendicular, key=abs)


def run(w, layout, dt):
    def policy(agent_id, rng):
        velocity = 0j
        previous_offsets = {}

        def act(observation):
            nonlocal velocity, previous_offsets
            offsets = {
                peer.id: cmath.rect(peer.range_m, observation.self_state.heading + peer.bearing_rad)
                for peer in observation.relative_neighbors
            }
            if len(offsets) != 2:
                raise RuntimeError(f"Robot {agent_id} lost a neighbor at step {observation.step}")
            # The relative displacement between ticks yields v_neighbor - v_self.
            alignment = sum(
                (offset - previous_offsets.get(peer, offset)) / observation.dt
                for peer, offset in offsets.items()
            )
            previous_offsets = offsets
            goal = goal_offset(*offsets.values())
            formation = goal / abs(goal) if abs(goal) > 1e-12 else 0j
            velocity += observation.dt * (alignment + formation)  # Eq. (1.2)
            if abs(velocity) > MAX_SPEED:
                velocity *= MAX_SPEED / abs(velocity)
            return w.Action(speed=abs(velocity), heading=cmath.phase(velocity), scan=False)

        return act

    start = tuple(w.AgentState(str(i), 120 + p.real, 120 + p.imag) for i, p in enumerate(layout))
    steps = round(HORIZON / dt)
    scenario = w.Scenario(
        w.World(240, 240), start, dt=dt, steps=steps, max_speed=MAX_SPEED,
        max_turn_rate=math.pi / dt, neighbor_topology=w.Complete(),
        neighbor_radius_m=SENSING_RADIUS, neighbor_mode="relative", stop_on_all_found=False,
    )
    simulation = w.Simulation(scenario, policy)
    distances = []
    for step in range(steps + 1):
        agents = simulation.snapshot.agents if step == 0 else simulation.step().agents
        distances.append(tuple(
            math.hypot(first.x - second.x, first.y - second.y)
            for first, second in combinations(agents, 2)
        ))

    errors = [max(abs(distance - TARGET_SPACING) for distance in edges) for edges in distances]
    last_outside = max((step for step, error in enumerate(errors) if error > SPACING_TOLERANCE), default=-1)
    tail_error = max(errors[-round(TAIL_SECONDS / dt):])
    return {
        "initial_edges_over_20_m": sum(d > 2 * TARGET_SPACING for d in distances[0]),
        "initial_edges_m": distances[0],
        "final_edges_m": distances[-1],
        "settled_by_s": None if last_outside == steps else (last_outside + 1) * dt,
        "max_error_in_final_5_s_m": tail_error,
        "matches_convergence": tail_error <= SPACING_TOLERANCE,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, help="Use this wheel instead of the checkout")
    args = parser.parse_args()
    package = args.wheel or Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(package.resolve()))
    import waspnest as w

    results = [{"dt_s": dt, **run(w, layout, dt)} for dt in (0.02, 0.01) for layout in LAYOUTS]
    print(json.dumps({
        "waspnest_version": w.__version__, "horizon_s": HORIZON,
        "spacing_tolerance_m": SPACING_TOLERANCE, "results": results,
    }, indent=2))
    return int(not all(result["matches_convergence"] for result in results))


if __name__ == "__main__":
    sys.exit(main())
