"""Vicsek-inspired local circular-mean alignment with angular noise."""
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


# Unlike Boids, every particle moves at a constant speed and has only an alignment rule.
SPEED = 0.2
DT = 1.0
RADIUS = 18.0


def vicsek(noise):
    # Return a factory so we can run the same model with different noise settings.
    def factory(agent_id, rng):
        def policy(obs):
            # We include ourselves in the neighborhood too.
            headings = [obs.self_state.heading] + [p.heading for p in obs.neighbors]

            # Angles wrap around at +/- pi, so an ordinary mean would be wrong.
            # Average the sine and cosine components, then turn them back into an angle.
            mean = math.atan2(sum(math.sin(h) for h in headings),
                              sum(math.cos(h) for h in headings))

            # Add random noise. Eta is the full interval width, in radians.
            # WaspNest gives us a seeded random generator for each particle.
            return wn.Action(speed=SPEED, heading=mean+rng.uniform(-noise/2, noise/2),
                             scan=False)

        return policy

    return factory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--noise", type=float, default=0.3)
    parser.add_argument("--output", type=Path, default=Path("vicsek_results"))
    args = parser.parse_args()
    if not math.isfinite(args.noise) or not 0 <= args.noise <= math.tau:
        parser.error("--noise must be between 0 and 2*pi radians")

    # Keeping this initialization the same lets us compare low and high noise
    # without accidentally changing the starting particle positions.
    rng = random.Random(args.seed)
    agents = []
    for index in range(40):
        x = rng.uniform(480, 520)
        y = rng.uniform(480, 520)
        heading = rng.uniform(-math.pi, math.pi)
        agents.append(wn.AgentState(str(index), x, y, heading=heading))

    # The largest possible displacement is 24 m, so particles won't touch the
    # edge of this large closed world. This is not the paper's periodic world.
    scenario = wn.Scenario(
        wn.World(1000, 1000), tuple(agents), dt=DT, steps=120,
        max_speed=SPEED, max_turn_rate=math.pi/DT,
        neighbor_topology=wn.Complete(), neighbor_radius_m=RADIUS,
        stop_on_all_found=False,
    )
    frames = run(scenario, vicsek(args.noise), args.seed)

    # A single final value could be noisy. Average the last 20 steps as well.
    tail_polarization = [polarization(frame.agents) for frame in frames[-20:]]
    write_run(args.output, frames, {
        "model": "Vicsek-inspired finite flock",
        "seed": args.seed,
        "angular_noise_rad": args.noise,
        "steps": scenario.steps,
        "agents": len(agents),
        "initial_polarization": polarization(frames[0].agents),
        "final_polarization": tail_polarization[-1],
        "mean_last_20_polarization": sum(tail_polarization)/len(tail_polarization),
    })


if __name__ == "__main__":
    main()

