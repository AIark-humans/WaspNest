"""Olfati-Saber alpha-alpha inspired particle flock, without a migration objective."""
import argparse
import csv
import json
import math
from pathlib import Path
import random

import waspnest as wn


def write_run(output, frames, summary):
    """Save the trajectory and a small summary of the experiment."""
    # Make a fresh folder so rerunning a tutorial can't overwrite an earlier run.
    output.mkdir(parents=True, exist_ok=False)

    # Each row is one particle's pose at one time step, including the initial state.
    with (output / "trajectory.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "step", "time_s", "agent", "x_m", "y_m",
            "z_m", "heading_rad", "pitch_rad",
        ])

        for frame in frames:
            for agent in frame.agents:
                # Planar particles do not have a z coordinate. Leave that cell blank.
                z = agent.z if agent.z is not None else ""
                writer.writerow([
                    frame.step, frame.time_s, agent.id,
                    agent.x, agent.y, z, agent.heading, agent.pitch,
                ])

    # Record which package version produced the numbers, so they're reproducible.
    summary["waspnest_version"] = wn.__version__
    summary_text = json.dumps(summary, indent=2)
    (output / "summary.json").write_text(summary_text + "\n", encoding="utf-8")
    print(summary_text)


def run(scenario, factory, seed):
    # WaspNest updates every particle from the same previous time step.
    simulation = wn.Simulation(scenario, factory, seed=seed)

    # Save the initial snapshot too; it'll let us compare before and after.
    frames = [simulation.snapshot]
    for _ in range(scenario.steps):
        frames.append(simulation.step())
    return frames


# A short step keeps the discrete update close to the continuous idealization.
DT = 0.05
DESIRED_DISTANCE = 4.0
RADIUS = 1.4 * DESIRED_DISTANCE
EPSILON = 0.1
MAX_SPEED = 2.0


def sigma_norm(distance):
    # A smooth distance function from the paper. This also behaves well at zero.
    return (math.sqrt(1 + EPSILON * distance**2) - 1) / EPSILON


def bump(z, h=0.2):
    # Give close neighbors full weight, then gradually fade their influence
    # to zero as they approach the observation radius.
    if z < h:
        return 1.0
    if z >= 1:
        return 0.0
    return 0.5 * (1 + math.cos(math.pi * (z-h)/(1-h)))


def phi(z):
    # The paper's action function with a=b=5 and c=0. Negative values push
    # particles apart; positive values pull them together.
    return 5.0*z / math.sqrt(1 + z*z)


def alpha_alpha(agent_id, rng):
    # Unlike the previous tutorials, we need the last observation to estimate
    # velocity. A separate policy factory keeps this memory local to each particle.
    previous_position = None
    previous_offsets = {}

    def policy(obs):
        nonlocal previous_position, previous_offsets

        particle = obs.self_state
        own_position = (particle.x, particle.y)
        if previous_position is None:
            own_velocity = (0.0, 0.0)
        else:
            own_velocity = tuple(
                (current-old)/obs.dt
                for current, old in zip(own_position, previous_position)
            )

        acceleration = [0.0, 0.0]
        current_offsets = {}
        for neighbor in obs.neighbors:
            offset = (neighbor.x-particle.x, neighbor.y-particle.y)
            current_offsets[neighbor.id] = offset
            distance = math.hypot(*offset)

            # Distance interaction: repel when too close, attract when too far
            # inside the observation radius.
            smooth_distance = sigma_norm(distance)
            adjacency = bump(smooth_distance/sigma_norm(RADIUS))
            gradient = adjacency * phi(smooth_distance-sigma_norm(DESIRED_DISTANCE))
            normalization = math.sqrt(1 + EPSILON*distance**2)

            # Velocity agreement: the change in relative displacement tells us
            # how a neighbor moves compared to us. New neighbors start with a
            # zero relative-velocity estimate until we have a second sample.
            last_offset = previous_offsets.get(neighbor.id, offset)
            relative_velocity = tuple(
                (new-old)/obs.dt for new, old in zip(offset, last_offset)
            )

            # Add both influences for this neighbor.
            for axis in range(2):
                acceleration[axis] += (
                    gradient*offset[axis]/normalization
                    + adjacency*relative_velocity[axis]
                )

        # Store the current sample before the simulator advances the positions.
        previous_position = own_position
        previous_offsets = current_offsets

        # Update velocity over one time step and convert it to the simulator's
        # speed and heading representation. This is an abstract numerical model.
        velocity = tuple(own_velocity[axis] + obs.dt*acceleration[axis] for axis in range(2))
        speed = min(MAX_SPEED, math.hypot(*velocity))
        if speed < 1e-12:
            return wn.Action(speed=0, scan=False)
        return wn.Action(speed=speed, heading=math.atan2(velocity[1], velocity[0]), scan=False)

    return policy


def neighbor_spacing_error(agents):
    # Find each particle's nearest neighbor, then average the absolute errors
    # relative to the desired spacing. This doesn't measure every pairwise edge.
    nearest_errors = []
    for agent in agents:
        distance = min(
            math.hypot(agent.x-other.x, agent.y-other.y)
            for other in agents if agent.id != other.id
        )
        nearest_errors.append(abs(distance-DESIRED_DISTANCE))
    return sum(nearest_errors)/len(nearest_errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("olfati_saber_results"))
    args = parser.parse_args()

    # Start from a slightly perturbed triangular lattice. We want to see how
    # a local near-equilibrium example settles, not prove global convergence.
    rng = random.Random(args.seed)
    agents = []
    for row in range(3):
        for col in range(4):
            x = 90 + (col+0.5*(row%2))*DESIRED_DISTANCE + rng.uniform(-0.6, 0.6)
            y = 90 + row*DESIRED_DISTANCE*math.sqrt(3)/2 + rng.uniform(-0.6, 0.6)
            agents.append(wn.AgentState(f"{row}-{col}", x, y))

    scenario = wn.Scenario(
        wn.World(200, 200), tuple(agents), dt=DT, steps=240,
        max_speed=MAX_SPEED, max_turn_rate=math.pi/DT,
        neighbor_topology=wn.Complete(), neighbor_radius_m=RADIUS,
        stop_on_all_found=False,
    )
    frames = run(scenario, alpha_alpha, args.seed)

    # Compare the mean nearest-neighbor spacing error before and after.
    write_run(args.output, frames, {
        "model": "Olfati-Saber alpha-alpha inspired",
        "seed": args.seed,
        "steps": scenario.steps,
        "agents": len(agents),
        "desired_spacing_m": DESIRED_DISTANCE,
        "initial_mean_nearest_spacing_error_m": neighbor_spacing_error(frames[0].agents),
        "final_mean_nearest_spacing_error_m": neighbor_spacing_error(frames[-1].agents),
    })


if __name__ == "__main__":
    main()

