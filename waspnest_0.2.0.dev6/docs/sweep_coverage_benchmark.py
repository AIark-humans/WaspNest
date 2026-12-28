"""Reconstruct Jamshidpey and Liu's 25-UAV coverage experiments in WaspNest."""

import argparse
import cmath
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import defaultdict
import json
import math
from pathlib import Path
import random
from statistics import fmean, median, pstdev
import sys
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import waspnest as w


DT = 0.04  # Inferred from the published sweep logs: 25 samples per metre at 1 m/s.
SIDE = 40
MARGIN = 20
TARGET_SPEED = 1.0
SAMPLE_ALTITUDE = 1.5
SUPERVISOR_ALTITUDE = 4.0
TURN_RATE = math.pi / 2  # Assumption for decentralized turns in place.
PREPARATION_SPEED = 2.0  # Assumption for the fastest leaf during a paused SoNS rotation.
METHODS = ("SoNS-BS", "SoNS-RW", "RB", "LDR-Random", "LDR-Repulsive", "PM")
REFERENCE_NAMES = {"MNS-BS": "SoNS-BS", "MNS-RW": "SoNS-RW"}
# Supervisor placements over the leaf groups. The brain is at the centre of the line.
FORMATION_OFFSETS = (0, -8, -4, 4, 8, *(i + 0.5 for i in range(-10, 10)))


def wrap(angle):
    return (angle + math.pi) % math.tau - math.pi


def cell_at(point):
    x = math.floor(point.real - MARGIN)
    y = math.floor(point.imag - MARGIN)
    return y * SIDE + x if 0 <= x < SIDE and 0 <= y < SIDE else None


def uniformity(counts):
    middle = median(counts)
    return -sum(abs(count - middle) for count in counts) / len(counts)


class Coverage:
    def __init__(self):
        self.counts = [0] * (SIDE * SIDE)
        self.occupied = [None] * 25
        self.sampled = [False] * 25
        self.unique = 0

    def observe(self, previous, snapshot):
        scanning = set(snapshot.scanning)
        for index, agent in enumerate(snapshot.agents):
            cell = cell_at(complex(agent.x, agent.y))
            if cell != self.occupied[index]:
                self.occupied[index] = cell
                self.sampled[index] = False
            if cell is None or self.sampled[index] or agent.id not in scanning:
                continue
            start = previous.agents[index]
            if agent.z != SAMPLE_ALTITUDE or math.hypot(agent.x - start.x, agent.y - start.y) > DT + 1e-9:
                continue
            self.unique += self.counts[cell] == 0
            self.counts[cell] += 1
            self.sampled[index] = True

    def metrics(self):
        windows = (
            [count for row in range(y, y + 10) for count in self.counts[row * SIDE + x:row * SIDE + x + 10]]
            for y in range(SIDE - 9) for x in range(SIDE - 9)
        )
        return uniformity(self.counts), fmean(map(uniformity, windows))


class Formation:
    def __init__(self, method, seed):
        self.method = method
        self.rng = random.Random(seed)
        corner = complex(MARGIN + SIDE, MARGIN)
        self.initial = corner if method == "SoNS-RW" else corner + complex(-10, 0.5)
        self.angle = self.rng.uniform(math.pi / 2, math.pi) if method == "SoNS-RW" else math.pi / 2
        self.stage = "advance"
        self.new_angle = self.angle
        self.rotation_target = self.angle
        self.target = self.initial
        self.sampling = True

    def agents(self):
        lateral = cmath.rect(1, self.angle - math.pi / 2)
        return tuple(
            w.AgentState(f"{i:02d}", point.real, point.imag, self.angle,
                         z=SUPERVISOR_ALTITUDE if i < 5 else SAMPLE_ALTITUDE)
            for i, offset in enumerate(FORMATION_OFFSETS)
            for point in (self.initial + lateral * offset,)
        )

    def sweep(self, point):
        north = MARGIN + SIDE + 0.5
        west = MARGIN + 10
        if self.stage == "advance" and point.imag >= north - 1e-9:
            self.stage = "shift"
        if self.stage == "shift" and point.real <= west + 1e-9:
            self.stage = "return"
        self.sampling = self.stage != "shift"
        if self.stage == "advance":
            return complex(point.real, min(north, point.imag + DT))
        if self.stage == "shift":
            return complex(max(west, point.real - DT), point.imag)
        return point - DT * 1j  # The line does not need to rotate to translate south.

    def random_walk(self, point):
        direction = cmath.rect(1, self.angle)
        if self.stage == "advance":
            x, y = point.real - MARGIN, point.imag - MARGIN
            outside = ((x - SIDE, 0.0), (y - SIDE, math.pi / 2), (-x, math.pi), (-y, -math.pi / 2))
            candidates = [(d, a) for d, a in outside if cmath.rect(1, a).real * direction.real
                          + cmath.rect(1, a).imag * direction.imag > 1e-9]
            distance, normal = max(candidates)
            if distance < 0.95:
                self.sampling = True
                return point + direction * DT

            while True:
                candidate = self.rng.uniform(-math.pi, math.pi)
                if abs(wrap(candidate - self.angle - math.pi)) <= math.pi / 6:
                    continue
                if all(abs(wrap(candidate - a)) > math.pi / 2 for d, a in outside if d >= 0):
                    break
            self.new_angle = candidate
            adjust = wrap(normal - self.angle)
            turning = wrap(candidate - self.angle)
            self.stage = "adjust" if 0 < adjust * turning and abs(adjust) < abs(turning) else "prepare"
            self.rotation_target = normal if self.stage == "adjust" else candidate

        angular_delta = wrap(self.rotation_target - self.angle)
        self.sampling = self.stage == "adjust"
        tip_speed = TARGET_SPEED if self.sampling else PREPARATION_SPEED
        cap = DT * tip_speed / 9.5
        self.angle = wrap(self.angle + math.copysign(min(abs(angular_delta), cap), angular_delta))
        if abs(angular_delta) <= cap:
            if self.stage == "adjust":
                self.stage = "prepare"
                self.rotation_target = self.new_angle
            else:
                self.stage = "advance"
        return point

    def policy(self, agent_id, rng):
        index = int(agent_id)
        offset = FORMATION_OFFSETS[index]

        def act(observation):
            point = complex(observation.self_state.x, observation.self_state.y)
            if index == 0:  # Scenario orders agent IDs, so the brain supplies the current command first.
                self.target = self.sweep(point) if self.method == "SoNS-BS" else self.random_walk(point)
            goal = self.target + cmath.rect(offset, self.angle - math.pi / 2)
            delta = goal - point
            return w.Action(speed=abs(delta) / DT, heading=cmath.phase(delta), scan=index >= 5 and self.sampling)

        return act


class LocalLinks:
    """Neighbour or radio links within a horizontal range at the common flight altitude."""

    def __init__(self, radius):
        self.radius = radius

    def edges(self, agents, step):
        limit = self.radius**2
        ranked = sorted(agents, key=lambda agent: agent.x)
        for i, first in enumerate(ranked):
            for second in ranked[i + 1:]:
                dx = second.x - first.x
                if dx > self.radius:
                    break
                if dx * dx + (second.y - first.y)**2 <= limit:
                    yield first.id, second.id
                    yield second.id, first.id

    def to_dict(self):
        return {"kind": "horizontal-radius", "radius": self.radius}


def decentralized_agents(seed):
    rng = random.Random(seed)
    # Restart a draw if random sequential placement jams in the narrow start strip.
    while True:
        points = []
        for _ in range(2500):
            p = complex(MARGIN + rng.uniform(10, 30), MARGIN + rng.uniform(0, 3))
            if all(abs(p - other) >= 1.5 for other in points):
                points.append(p)
                if len(points) == 25:
                    return tuple(w.AgentState(f"{i:02d}", q.real, q.imag, rng.uniform(0, math.pi),
                                              z=SAMPLE_ALTITUDE) for i, q in enumerate(points))


def wall_turn(point, heading, rng):
    x, y = point.real - MARGIN, point.imag - MARGIN
    walls = ((0.05 - x, math.pi), (x - SIDE + 0.05, 0),
             (0.05 - y, -math.pi / 2), (y - SIDE + 0.05, math.pi / 2))
    outward = [angle for distance, angle in walls if distance >= 0 and abs(wrap(heading - angle)) < math.pi / 2]
    if not outward:
        return None
    while True:
        candidate = rng.uniform(-math.pi, math.pi)
        if (abs(wrap(candidate - heading - math.pi)) > math.radians(5)
                and all(abs(wrap(candidate - angle)) > math.pi / 2 for angle in outward)):
            return candidate


def obstacle_turn(neighbors, pose, rng):
    closest = None
    for neighbor in neighbors:
        dx, dy = neighbor.x - pose.x, neighbor.y - pose.y
        distance = math.hypot(dx, dy)
        bearing = wrap(math.atan2(dy, dx) - pose.heading)
        if distance <= 1 and abs(bearing) <= math.pi / 2:
            priority, low, high = 0, 10, 30
        elif distance <= 2.5 and abs(bearing) <= math.pi / 3:
            priority, low, high = 1, 5, 70
        else:
            continue
        entry = (priority, distance, bearing, low, high)
        if closest is None or entry < closest:
            closest = entry
    if closest is None:
        return None
    _, _, bearing, low, high = closest
    return pose.heading - math.copysign(math.radians(rng.uniform(low, high)), bearing)


class Decentralized:
    def __init__(self, method):
        self.method = method
        self.pheromone_expiry = [0] * (SIDE * SIDE)
        self.radio = method.startswith("LDR-")

    def pheromone_turn(self, point, heading, step, rng):
        cell = cell_at(point)
        if cell is None:
            return None
        center = complex(cell % SIDE + MARGIN + 0.5, cell // SIDE + MARGIN + 0.5)
        directions = (0.0, -math.pi / 2, math.pi / 2)
        neighbors = [cell_at(center + 1.01 * cmath.rect(1, heading + a)) for a in directions]
        levels = [max(0, self.pheromone_expiry[c] - step) if c is not None else 0 for c in neighbors]
        total = sum(levels)
        if levels[0] == 0:
            return None
        chosen = rng.choices((0, -1, 1), weights=[total - level for level in levels])[0]
        return heading + chosen * math.pi / 4 if chosen else None

    def policy(self, agent_id, rng):
        destination = None
        cooldown_end = 0

        def act(observation):
            nonlocal destination, cooldown_end
            pose = observation.self_state
            point = complex(pose.x, pose.y)
            step = observation.step
            messages = observation.inbox
            threshold = 5 if self.method == "LDR-Random" else 3
            broadcast = ("dense" if len(messages) >= threshold else "present") if self.radio else None
            if destination is not None and abs(wrap(destination - pose.heading)) <= 1e-9:
                destination = None
            if destination is None:
                destination = wall_turn(point, pose.heading, rng)
                if destination is None:
                    destination = obstacle_turn(observation.neighbors, pose, rng)
                if destination is not None:
                    pause = 50 if self.method == "PM" else 350
                    turns = math.ceil(abs(wrap(destination - pose.heading)) / (TURN_RATE * DT))
                    cooldown_end = step + turns + pause
                elif step >= cooldown_end:
                    if self.method == "PM":
                        destination = self.pheromone_turn(point, pose.heading, step, rng)
                        pause = 25
                    elif self.radio and any(message.text == "dense" for message in messages):
                        if self.method == "LDR-Random":
                            destination, pause = pose.heading - math.radians(rng.uniform(70, 90)), 50
                        else:
                            senders = {message.sender for message in messages}
                            offset = sum(complex(a.x, a.y) - point for a in observation.neighbors if a.id in senders)
                            destination = cmath.phase(-offset) if offset else None
                            pause = 350
                    if destination is not None:
                        turns = math.ceil(abs(wrap(destination - pose.heading)) / (TURN_RATE * DT))
                        cooldown_end = step + turns + pause
            if destination is not None:
                return w.Action(heading=destination, scan=False, broadcast=broadcast)
            return w.Action(speed=TARGET_SPEED, scan=True, broadcast=broadcast)

        return act


def run_trial(method, seed, max_steps):
    formation = method.startswith("SoNS-")
    controller = Formation(method, seed) if formation else Decentralized(method)
    agents = controller.agents() if formation else decentralized_agents(seed)
    link_radius = 10 if method == "LDR-Random" else 5 if method == "LDR-Repulsive" else 2.5
    links = LocalLinks(link_radius)
    scenario = w.Scenario(
        w.World3D(SIDE + 2 * MARGIN, SIDE + 2 * MARGIN, 6), agents,
        dt=DT, steps=max_steps, stop_on_all_found=False,
        max_speed=PREPARATION_SPEED + 0.01, max_turn_rate=math.pi / DT if formation else TURN_RATE,
        neighbor_topology=None if formation else links,
        communication=w.Network(links) if method in ("LDR-Random", "LDR-Repulsive") else None,
    )
    simulation = w.Simulation(scenario, controller.policy, seed=seed)
    coverage = Coverage()
    first_coverage = None
    snapshot = simulation.snapshot
    for _ in range(max_steps):
        previous, snapshot = snapshot, simulation.step()
        coverage.observe(previous, snapshot)
        if method == "PM":
            for index, cell in enumerate(coverage.occupied):
                start = previous.agents[index]
                if cell is not None and cell != cell_at(complex(start.x, start.y)):
                    expiry = controller.pheromone_expiry[cell]
                    controller.pheromone_expiry[cell] = max(snapshot.step, expiry) + 5000
        if coverage.unique == SIDE * SIDE:
            first_coverage = snapshot.step
            break
    tcu, lcu = coverage.metrics() if first_coverage is not None else (None, None)
    return {"method": method, "seed": seed, "cct": first_coverage, "tcu": tcu, "lcu": lcu,
            "cells": coverage.unique, "steps": snapshot.step, "visits": sum(coverage.counts)}


def reference_trials(dataset):
    with ZipFile(dataset) as archive:
        for name in archive.namelist():
            if not name.endswith("/output.csv"):
                continue
            method, seed = name.split("/")[-3:-1]
            method = REFERENCE_NAMES.get(method, method)
            full, final = None, None
            for line in archive.read(name).decode().splitlines():
                fields = line.split(",")
                if full is None and int(fields[1]) == SIDE * SIDE:
                    full = fields
                final = fields
            local_values = archive.read(name.replace("output.csv", "LCU.csv")).decode().splitlines()
            yield {"method": method, "seed": int(seed), "cct": int(final[4]), "first_full": int(full[4]),
                   "tcu": -float(final[3]), "lcu": -fmean(map(float, local_values))}


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"]].append(row)
    output = {}
    for method in METHODS:
        trials = groups[method]
        if not trials:
            continue
        complete = [trial for trial in trials if trial["cct"] is not None]
        result = {"trials": len(trials), "completed": len(complete)}
        for metric in ("cct", "first_full", "tcu", "lcu"):
            values = [trial[metric] for trial in complete if metric in trial]
            if values:
                result[metric] = {"mean": fmean(values), "sd": pstdev(values)}
        output[method] = result
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, help="Authors' Zenodo zip (record 13764325)")
    parser.add_argument("--method", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--max-steps", type=int, default=50_000)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, help="New JSONL file for individual WaspNest runs")
    parser.add_argument("--summarize", nargs="+", type=Path, help="Summarize existing JSONL runs")
    args = parser.parse_args()
    if min(args.trials, args.max_steps, args.workers) < 1:
        parser.error("trials, max-steps, and workers must be positive")
    if args.summarize:
        rows = [json.loads(line) for path in args.summarize for line in path.read_text().splitlines()]
    else:
        jobs = [(method, seed, args.max_steps) for seed in range(1, args.trials + 1)
                for method in args.method if method != "SoNS-BS" or seed == 1]
        rows = []
        output = args.output.open("x") if args.output else None
        try:
            if args.workers == 1:
                for job in jobs:
                    row = run_trial(*job)
                    rows.append(row)
                    if output:
                        print(json.dumps(row), file=output, flush=True)
            else:
                with ProcessPoolExecutor(args.workers) as pool:
                    futures = [pool.submit(run_trial, *job) for job in jobs]
                    for future in as_completed(futures):
                        row = future.result()
                        rows.append(row)
                        if output:
                            print(json.dumps(row), file=output, flush=True)
        finally:
            if output:
                output.close()
    result = {"waspnest_version": w.__version__, "dt_s": DT, "waspnest": summarize(rows)}
    if args.dataset:
        result["reference"] = summarize(reference_trials(args.dataset))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
