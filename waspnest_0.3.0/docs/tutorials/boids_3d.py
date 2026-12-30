"""3D Boids: a small, seeded, abstract flocking animation experiment."""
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


def polarization(agents):
    """How well do the particles agree on a direction?"""
    # Average unit directions, not angles. Opposing directions cancel out.
    count = len(agents)
    mean_x = sum(math.cos(a.pitch) * math.cos(a.heading) for a in agents) / count
    mean_y = sum(math.cos(a.pitch) * math.sin(a.heading) for a in agents) / count
    mean_z = sum(math.sin(a.pitch) for a in agents) / count

    # 1 means all particles face the same direction; 0 means their headings cancel.
    return math.sqrt(mean_x*mean_x + mean_y*mean_y + mean_z*mean_z)


# The same set of rules works in both 2D and 3D.
DIMENSION = 3
SPEED = 1.0
DT = 0.2
RADIUS = 10.0
SEPARATION = 2.0


def position(agent):
    return (agent.x, agent.y, agent.z)


def direction(a):
    # Convert the stored orientation into a unit direction vector.
    return (math.cos(a.pitch)*math.cos(a.heading),
            math.cos(a.pitch)*math.sin(a.heading),
            math.sin(a.pitch))


def unit_vector(vector):
    # Normalizing keeps an average direction from becoming a larger force
    # just because there are more neighbors. A zero vector stays zero.
    length = math.sqrt(sum(component * component for component in vector))
    if length <= 1e-12:
        return (0.0,) * DIMENSION
    return tuple(component / length for component in vector)


def boids(agent_id, rng):
    # WaspNest calls this factory once per particle. Only the policy below
    # runs every time step. We don't need per-particle memory for these rules.
    def policy(obs):
        particle = obs.self_state
        heading = direction(particle)

        # If no neighbors are visible, just keep moving in the current direction.
        if not obs.neighbors:
            return wn.Action(speed=SPEED, heading=particle.heading, pitch=particle.pitch, scan=False)

        # Express neighbors' positions as offsets from our own position.
        # These are idealized observations, not a real sensing system.
        offsets = []
        particle_position = position(particle)
        for neighbor in obs.neighbors:
            neighbor_position = position(neighbor)
            offsets.append(tuple(
                other - own for own, other in zip(particle_position, neighbor_position)
            ))
        neighbor_count = len(offsets)

        # Rule 1: separation. The closer a neighbor is, the more we steer away.
        # Ignore a zero distance here to avoid dividing by zero.
        separation = [0.0] * DIMENSION
        for offset in offsets:
            distance = math.sqrt(sum(component*component for component in offset))
            if 1e-12 < distance < SEPARATION:
                for axis in range(DIMENSION):
                    separation[axis] -= offset[axis] / distance * (1 - distance/SEPARATION)

        # Rule 2: cohesion. Take the direction toward the neighbors' average position.
        average_offset = tuple(
            sum(offset[axis] for offset in offsets) / neighbor_count
            for axis in range(DIMENSION)
        )
        cohesion = unit_vector(average_offset)

        # Rule 3: alignment. Point in roughly the same direction as our neighbors.
        average_direction = tuple(
            sum(direction(neighbor)[axis] for neighbor in obs.neighbors) / neighbor_count
            for axis in range(DIMENSION)
        )
        alignment = unit_vector(average_direction)

        # Blend all three rules with the current heading. These are simple,
        # chosen animation weights, not optimized real-world parameters.
        desired = tuple(heading[k] + 1.6*alignment[k] + 0.3*cohesion[k]
                        + 2.4*separation[k] for k in range(DIMENSION))

        # If the directions happen to cancel, retain the current heading.
        if math.sqrt(sum(component*component for component in desired)) < 1e-12:
            desired = heading

        # In 3D we need both azimuth and vertical inclination.
        x, y, z = desired
        pitch = math.atan2(z, math.hypot(x, y))
        return wn.Action(speed=SPEED, heading=math.atan2(y, x), pitch=pitch, scan=False)

    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("boids_3d_results"))
    args = parser.parse_args()

    # Using a fixed seed gives us the same starting positions and orientations.
    rng = random.Random(args.seed)
    agents = []
    for index in range(24):
        x = rng.uniform(94, 106)
        y = rng.uniform(94, 106)
        heading = rng.uniform(-math.pi, math.pi)
        z = rng.uniform(94, 106)
        pitch = math.asin(rng.uniform(-1, 1))
        agents.append(wn.AgentState(str(index), x, y, heading=heading, z=z, pitch=pitch))

    # This is an empty world, with an ideal local neighborhood around each particle.
    # We disable early stopping because the tutorial has no object-search mission.
    scenario = wn.Scenario(
        wn.World3D(200, 200, 200), tuple(agents), dt=DT, steps=120,
        max_speed=SPEED, max_turn_rate=math.pi/DT,
        neighbor_topology=wn.Complete(), neighbor_radius_m=RADIUS,
        stop_on_all_found=False,
    )

    # Run the example and report the initial and final alignment.
    frames = run(scenario, boids, args.seed)
    write_run(args.output, frames, {
        "model": "Boids-inspired 3D",
        "seed": args.seed,
        "steps": scenario.steps,
        "agents": len(agents),
        "initial_polarization": polarization(frames[0].agents),
        "final_polarization": polarization(frames[-1].agents),
    })


if __name__ == "__main__":
    main()

