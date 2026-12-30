"""Replay the SPACE HouseExpo and KTH benchmarks in WaspNest."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import subprocess
import sys
from xml.etree import ElementTree

import numpy as np
from numba import njit
from scipy.ndimage import label

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import waspnest as w


METHODS = ("frontier", "mmpf", "alloc", "flow", "stig")
# The stock ARGoS foot-bot body, wheel geometry, and proximity sensor ring.
BODY_RADIUS = float(np.float32(0.085036758))
WHEEL_TRACK = float(np.float32(0.14))
PROXIMITY_RANGE = float(np.float32(0.1))
RAY_ANGLES = (np.arange(24) + 0.5) * math.tau / 24
GRID_DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))
UNREACHABLE = np.int32(100_000_000)


@njit(cache=True)
def disk_fits(walls, cell, x, y, radius):
    side = walls.shape[0] * cell
    if x < radius or y < radius or x > side - radius or y > side - radius:
        return False
    for row in range(int((y - radius) / cell), min(walls.shape[0], int((y + radius) / cell) + 1)):
        for col in range(int((x - radius) / cell), min(walls.shape[1], int((x + radius) / cell) + 1)):
            if walls[row, col]:
                dx = max(col * cell - x, 0.0, x - (col + 1) * cell)
                dy = max(row * cell - y, 0.0, y - (row + 1) * cell)
                if dx * dx + dy * dy < radius * radius:
                    return False
    return True


@njit(cache=True)
def clip_disk_move(walls, cell, x, y, end_x, end_y, radius):
    if disk_fits(walls, cell, end_x, end_y, radius):
        return end_x, end_y
    low, high = 0.0, 1.0
    for _ in range(24):
        fraction = (low + high) * 0.5
        if disk_fits(walls, cell, x + fraction * (end_x - x), y + fraction * (end_y - y), radius):
            low = fraction
        else:
            high = fraction
    return x + low * (end_x - x), y + low * (end_y - y)


@njit(cache=True)
def separate_disks(positions, walls, cell, minimum):
    """The WaspNest endpoint separation loop specialized for planar foot-bots."""
    tolerance = minimum * 1e-12
    cutoff = (minimum - tolerance) ** 2
    for _ in range(16):
        changed = False
        for i in range(len(positions)):
            for j in range(i + 1, len(positions)):
                x, y = positions[i]
                u, v = positions[j]
                dx, dy = u - x, v - y
                if dx * dx + dy * dy >= cutoff:
                    continue
                gap = math.hypot(dx, dy)
                half = (minimum - gap) / 2
                directions = ((dx / gap, dy / gap), (0.0, 0.0)) if gap else ((1.0, 0.0), (0.0, 1.0))
                best_gap = gap
                for ax, ay in directions:
                    if ax == 0 and ay == 0:
                        break
                    left_x, left_y = clip_disk_move(walls, cell, x, y, x - half * ax, y - half * ay, BODY_RADIUS)
                    right_x, right_y = clip_disk_move(walls, cell, u, v, u + half * ax, v + half * ay, BODY_RADIUS)
                    remaining = minimum - math.hypot(left_x - right_x, left_y - right_y)
                    if remaining > tolerance:
                        left_x, left_y = clip_disk_move(
                            walls, cell, left_x, left_y, left_x - remaining * ax, left_y - remaining * ay, BODY_RADIUS)
                    remaining = minimum - math.hypot(left_x - right_x, left_y - right_y)
                    if remaining > tolerance:
                        right_x, right_y = clip_disk_move(
                            walls, cell, right_x, right_y, right_x + remaining * ax, right_y + remaining * ay, BODY_RADIUS)
                    new_gap = math.hypot(left_x - right_x, left_y - right_y)
                    if new_gap > best_gap:
                        positions[i, 0], positions[i, 1] = left_x, left_y
                        positions[j, 0], positions[j, 1] = right_x, right_y
                        best_gap = new_gap
                        changed = True
                    if minimum - best_gap <= tolerance:
                        break
        if not changed:
            break
    return positions


@njit(cache=True)
def wall_distance(walls, cell, x, y, dx, dy, limit):
    """Distance along a unit ray to the first occupied raster cell."""
    row, col = math.floor(y / cell), math.floor(x / cell)
    sx, sy = (1 if dx > 0 else -1), (1 if dy > 0 else -1)
    next_x = (((col + (dx > 0)) * cell - x) / dx) if dx != 0 else math.inf
    next_y = (((row + (dy > 0)) * cell - y) / dy) if dy != 0 else math.inf
    step_x = abs(cell / dx) if dx != 0 else math.inf
    step_y = abs(cell / dy) if dy != 0 else math.inf
    distance = 0.0
    while distance <= limit:
        if row < 0 or col < 0 or row >= walls.shape[0] or col >= walls.shape[1] or walls[row, col]:
            return distance
        if next_x < next_y:
            distance = next_x
            next_x += step_x
            col += sx
        else:
            distance = next_y
            next_y += step_y
            row += sy
    return math.inf


@njit(cache=True)
def proximity(walls, cell, poses):
    """Sum the stock proximity readings weighted by their local ray directions."""
    signals = np.zeros((len(poses), 2))
    close = np.empty(len(poses), dtype=np.int64)
    near2 = (2 * BODY_RADIUS + PROXIMITY_RANGE) ** 2
    for i in range(len(poses)):
        x, y, yaw = poses[i]
        count = 0
        for j in range(len(poses)):
            if i != j and (poses[j, 0] - x) ** 2 + (poses[j, 1] - y) ** 2 <= near2:
                close[count] = j
                count += 1
        for angle in RAY_ANGLES:
            dx, dy = math.cos(yaw + angle), math.sin(yaw + angle)
            ox, oy = x + BODY_RADIUS * dx, y + BODY_RADIUS * dy
            nearest = wall_distance(walls, cell, ox, oy, dx, dy, PROXIMITY_RANGE)
            for k in range(count):
                j = close[k]
                vx, vy = poses[j, 0] - ox, poses[j, 1] - oy
                forward = vx * dx + vy * dy
                perp = vx * dy - vy * dx
                discriminant = BODY_RADIUS**2 - perp**2
                if discriminant >= 0:
                    depth = math.sqrt(discriminant)
                    if forward + depth >= 0:
                        nearest = min(nearest, max(0.0, forward - depth))
            if nearest <= PROXIMITY_RANGE:
                value = 1.0 if nearest < 0.009889556 else 0.0100527 / (nearest + 0.000163144)
                signals[i, 0] -= value * math.cos(angle)
                signals[i, 1] -= value * math.sin(angle)
    return signals


@njit(cache=True)
def pairs_within(poses, radius):
    n = len(poses)
    pairs = np.empty((n * (n - 1) // 2, 2), dtype=np.int64)
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            if (poses[i, 0] - poses[j, 0]) ** 2 + (poses[i, 1] - poses[j, 1]) ** 2 < radius**2:
                pairs[count, 0], pairs[count, 1] = i, j
                count += 1
    return pairs[:count]


@njit(cache=True)
def visible_pairs(positions, radius, walls, cell):
    pairs = pairs_within(positions, radius)
    visible = np.empty_like(pairs)
    count = 0
    for i, j in pairs:
        x, y = positions[i]
        sx, sy = positions[j, 0] - x, positions[j, 1] - y
        distance = math.hypot(sx, sy)
        if distance <= 1e-3:
            continue
        dx, dy = sx / distance, sy / distance
        target_surface = max(0.0, distance - BODY_RADIUS)
        if wall_distance(walls, cell, x, y, dx, dy, target_surface) < target_surface:
            continue
        clear = True
        for k in range(len(positions)):
            if k == i or k == j:
                continue
            vx, vy = positions[k, 0] - x, positions[k, 1] - y
            forward = vx * dx + vy * dy
            if forward < -BODY_RADIUS or forward > distance:
                continue
            perp = vx * dy - vy * dx
            depth2 = BODY_RADIUS**2 - perp**2
            if depth2 >= 0:
                depth = math.sqrt(depth2)
                if forward + depth >= 0 and forward - depth < target_surface:
                    clear = False
                    break
        if clear:
            visible[count, 0], visible[count, 1] = i, j
            count += 1
    return visible[:count]


@njit(cache=True)
def wheel_actions(poses, vectors, pairs, radius, repulsion, tangent, max_speed, dt):
    """Apply the noise-free body-frame readings in WaspNest's sorted peer order."""
    for i, j in pairs:
        dx, dy = poses[j, 0] - poses[i, 0], poses[j, 1] - poses[i, 1]
        distance = math.hypot(dx, dy)
        if not 1e-3 < distance < radius:
            continue
        weight = 1 - distance / radius
        for src, ox, oy in ((i, dx, dy), (j, -dx, -dy)):
            bearing = (math.atan2(oy, ox) - poses[src, 2] + math.pi) % math.tau - math.pi
            cosine, sine = math.cos(bearing), math.sin(bearing)
            vectors[src, 0] -= repulsion * weight * cosine
            vectors[src, 1] -= repulsion * weight * sine
            vectors[src, 0] += tangent * weight * sine
            vectors[src, 1] -= tangent * weight * cosine
    output = np.empty_like(vectors)
    for i, (vx, vy) in enumerate(vectors):
        yaw = poses[i, 2]
        if math.hypot(vx, vy) < 1e-4:
            output[i, 0], output[i, 1] = 0.3 * max_speed, yaw
            continue
        error = math.atan2(vy, vx)
        base = max_speed * max(0.0, math.cos(error))
        turn = max_speed * math.tanh(2 * error)
        left = max(-max_speed, min(max_speed, base - turn))
        right = max(-max_speed, min(max_speed, base + turn))
        output[i, 0] = (left + right) / 2
        output[i, 1] = yaw + dt * (right - left) / WHEEL_TRACK
    return output


@njit(cache=True)
def reveal(grid, truth, reachable, trail, density, poses, cell, radius, decay_trail, decay_density):
    """The authors reveal a disc of cell centres, including cells behind walls."""
    n = grid.shape[0]
    extent = math.ceil(radius / cell)
    trail *= decay_trail
    density *= decay_density
    discoveries = updated = 0
    for x, y, _ in poses:
        col = min(n - 1, max(0, math.floor(x / cell)))
        row = min(n - 1, max(0, math.floor(y / cell)))
        density[row, col] += 1.0
        for iy in range(max(0, row - extent), min(n, row + extent + 1)):
            dy2 = ((iy + 0.5) * cell - y) ** 2
            for ix in range(max(0, col - extent), min(n, col + extent + 1)):
                if ((ix + 0.5) * cell - x) ** 2 + dy2 <= radius**2:
                    value = truth[iy, ix]
                    if grid[iy, ix] == -1:
                        grid[iy, ix] = value
                        discoveries += value == 0 and reachable[iy, ix]
                        updated += 1
                    if value == 0:
                        trail[iy, ix] += 1.0
    return discoveries, updated


@njit(cache=True)
def frontier_distances(grid):
    n = grid.shape[0]
    queue = np.empty(n * n, dtype=np.int32)
    size = 0
    for row in range(n):
        for col in range(n):
            if grid[row, col] != 0:
                continue
            for dr, dc in GRID_DIRECTIONS:
                y, x = row + dr, col + dc
                if 0 <= y < n and 0 <= x < n and grid[y, x] == -1:
                    queue[size] = row * n + col
                    size += 1
                    break

    return distances_from(grid, queue, size)


@njit(cache=True)
def distances_from(grid, queue, size):
    n = grid.shape[0]
    distances = np.full((n, n), UNREACHABLE, dtype=np.int32)
    for index in range(size):
        row, col = divmod(queue[index], n)
        distances[row, col] = 0
    head = 0
    while head < size:
        row, col = divmod(queue[head], n)
        head += 1
        next_distance = distances[row, col] + 1
        for dr, dc in GRID_DIRECTIONS:
            y, x = row + dr, col + dc
            if 0 <= y < n and 0 <= x < n and grid[y, x] != 1 and distances[y, x] == UNREACHABLE:
                distances[y, x] = next_distance
                queue[size] = y * n + x
                size += 1
    return distances


def allocation_fields(grid, frontier, coarse):
    """Keep the 16 largest coarse frontier regions and compute a BFS from each."""
    n = grid.shape[0]
    cols = (n + coarse - 1) // coarse
    rows, columns = np.nonzero(frontier == 0)
    bins = (rows // coarse) * cols + columns // coarse
    counts = np.bincount(bins)
    regions = np.flatnonzero(counts)
    if len(regions) > 16:
        regions = regions[np.argsort(-counts[regions], kind="stable")[:16]]
    queue = np.empty(n * n, dtype=np.int32)
    pos = rows * n + columns
    fields = np.empty((len(regions), n, n), dtype=np.int32)
    for k, region in enumerate(regions):
        sources = pos[bins == region]
        queue[:len(sources)] = sources
        fields[k] = distances_from(grid, queue, len(sources))
    return fields


def allocate(fields, poses, cell):
    """Choose a reachable region by best MinPos rank, breaking ties on distance."""
    if not len(fields):
        return np.full(len(poses), -1)
    cells = np.clip(np.floor(poses[:, :2] / cell).astype(int), 0, fields.shape[1] - 1)
    distances = fields[:, cells[:, 1], cells[:, 0]]
    ranks = np.argsort(np.argsort(distances, axis=1, kind="stable"), axis=1)
    prices = ranks.astype(np.int64) * UNREACHABLE + distances
    prices[distances == UNREACHABLE] = np.iinfo(np.int64).max
    assigned = np.argmin(prices, axis=0)
    assigned[np.all(distances == UNREACHABLE, axis=0)] = -1
    return assigned

@njit(cache=True)
def field_value(field, row, col, fallback):
    if 0 <= row < field.shape[0] and 0 <= col < field.shape[1] and field[row, col] < 1e7:
        return float(field[row, col])
    return fallback


@njit(cache=True)
def unit_descent(field, row, col):
    center = field_value(field, row, col, 0.0)
    x = field_value(field, row, col - 1, center) - field_value(field, row, col + 1, center)
    y = field_value(field, row - 1, col, center) - field_value(field, row + 1, col, center)
    size = math.hypot(x, y)
    return (x / size, y / size) if size > 1e-6 else (0.0, 0.0)


@njit(cache=True)
def guidance(frontier, trail, density, poses, cell, wf, we, wd, regions, assigned):
    result = np.zeros((len(poses), 2))
    for i, (x, y, yaw) in enumerate(poses):
        col = min(frontier.shape[1] - 1, max(0, math.floor(x / cell)))
        row = min(frontier.shape[0] - 1, max(0, math.floor(y / cell)))
        field = frontier if assigned[i] < 0 else regions[assigned[i]]
        fx, fy = unit_descent(field, row, col)
        ex, ey = unit_descent(trail, row, col)
        dx, dy = unit_descent(density, row, col)
        gx, gy = wf * fx + we * ex + wd * dx, wf * fy + we * ey + wd * dy
        length = math.hypot(gx, gy)
        if length > 1e-3:
            cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
            result[i, 0] = (cos_yaw * gx + sin_yaw * gy) / length
            result[i, 1] = (cos_yaw * gy - sin_yaw * gx) / length
    return result


@dataclass(frozen=True)
class FootBotWorld:
    walls: np.ndarray
    cell: float

    def contains(self, x, y):
        return disk_fits(self.walls, self.cell, x, y, BODY_RADIUS)

    def resolve_move(self, x, y, end_x, end_y):
        return clip_disk_move(self.walls, self.cell, x, y, end_x, end_y, BODY_RADIUS)

    def to_dict(self):
        return {"kind": "space-footbot", "wall_grid": self.walls.tolist(), "cell": self.cell}


class FootBotSimulation(w.Simulation):
    def _separate_agents(self, minimum, resolve_move):
        world = self.scenario.world
        positions = np.array([(a.x, a.y) for a in self.agents])
        separated = separate_disks(positions, world.walls, world.cell, minimum)
        return tuple(replace(a, x=float(x), y=float(y)) if a.x != x or a.y != y else a
                     for a, (x, y) in zip(self.agents, separated))


class BatchedFootBotSimulation(FootBotSimulation):
    """Batch deterministic sensor steering and submit standard WaspNest actions."""

    def _choose_actions(self, agents, step, inboxes):
        world = self.scenario.world
        radius, repulsion, tangent = self.avoidance
        pairs = visible_pairs(self.benchmark_poses[:, :2], radius, world.walls, world.cell)
        wheels = wheel_actions(self.benchmark_poses, self.benchmark_vectors, pairs, radius, repulsion,
                               tangent, self.scenario.max_speed, self.scenario.dt)
        return [w.Action(speed=float(speed), heading=float(yaw), scan=False) for speed, yaw in wheels]


@dataclass(frozen=True)
class LocalLinks:
    radius: float
    walls: np.ndarray
    cell: float

    def edges(self, agents, step):
        xy = np.array([(a.x, a.y) for a in agents])
        for i, j in visible_pairs(xy, self.radius, self.walls, self.cell):
            yield agents[i].id, agents[j].id
            yield agents[j].id, agents[i].id

    def to_dict(self):
        return {"kind": "space-neighbor-range", "radius_m": self.radius}


def parse_map(xml_path):
    config = ElementTree.parse(xml_path).getroot()
    loop = config.find("./loop_functions/params").attrib
    policy = config.find("./controllers/explore_controller/params").attrib
    control_dt = 1 / float(config.find("./framework/experiment").get("ticks_per_second"))
    side, n = float(loop["arena"]), int(loop["grid"])
    cell = side / n
    walls = np.zeros((n, n), dtype=np.bool_)
    truth = np.zeros((n, n), dtype=np.int8)
    boxes = config.findall("./arena/box")
    sizes = [tuple(map(float, box.get("size").split(",")[:2])) for box in boxes]
    # The KTH generator rounds the count of 0.15 m cells to fit an integer-sized arena.
    # The ARGoS scorer still uses arena / grid, which is slightly different on some maps.
    physical_cell = math.gcd(*(round(dim * 1000) for size in sizes for dim in size)) / 1000 or cell
    for box, (sx, sy) in zip(boxes, sizes):
        cx, cy, _ = map(float, box.find("body").get("position").split(","))
        xmin, xmax = cx - sx / 2, cx + sx / 2
        ymin, ymax = cy - sy / 2, cy + sy / 2
        # Physical box geometry and the source's inclusive-endpoint occupancy scorer differ.
        ix0, ix1 = (round((p + side / 2) / physical_cell) for p in (xmin, xmax))
        iy0, iy1 = (round((p + side / 2) / physical_cell) for p in (ymin, ymax))
        walls[iy0:iy1, ix0:ix1] = True
        jx0, jx1 = (min(n - 1, max(0, math.floor((p + side / 2) / cell))) for p in (xmin, xmax))
        jy0, jy1 = (min(n - 1, max(0, math.floor((p + side / 2) / cell))) for p in (ymin, ymax))
        truth[jy0:jy1 + 1, jx0:jx1 + 1] = 1
    components, _ = label(truth == 0)
    sizes = np.bincount(components.ravel())
    sizes[0] = 0
    reachable = components == np.argmax(sizes)
    position = config.find("./arena/distribute/position")
    low = np.array([float(v) + side / 2 for v in position.get("min").split(",")[:2]])
    high = np.array([float(v) + side / 2 for v in position.get("max").split(",")[:2]])
    attempts = int(config.find("./arena/distribute/entity").get("max_trials"))
    return FootBotWorld(walls, physical_cell), truth, reachable, loop, policy, control_dt, low, high, attempts


def spawn(world, low, high, seed, attempts, count):
    """Rebuild the stock ARGoS MT19937 deployment stream and reject disk overlaps."""
    scale = 2**32 - 1
    seeder = np.random.RandomState(seed)
    first_word = int(seeder.randint(0, 2**32, dtype=np.uint32))
    rng = np.random.RandomState(int(1 + first_word / scale * (scale - 1)))
    agents = []
    for i in range(count):
        for _ in range(attempts + 1):
            dx, dy, direction = rng.randint(0, 2**32, size=3, dtype=np.uint32) / scale
            x, y = low + np.array([dx, dy]) * (high - low)
            if world.contains(float(x), float(y)) and all(
                math.hypot(agent.x - x, agent.y - y) >= 2 * BODY_RADIUS for agent in agents
            ):
                agents.append(w.AgentState(f"fb{i}", float(x), float(y), float(direction * math.tau)))
                break
        else:
            raise ValueError(f"Seed {seed} could not place {count} robots in the published deploy box")
    return tuple(agents)


def run_trial(xml_path, row, trace_dir=None, native_observations=False):
    method, seed, count = row["method"], int(row["seed"]), int(row["N"])
    world, truth, reachable, loop, policy, dt, low, high, attempts = parse_map(xml_path)
    score_cell = float(loop["arena"]) / int(loop["grid"])
    max_steps = int(loop["max_ticks"])
    warmup = int(loop.get("warmup", "50"))
    sensing_radius = float(loop["sense_radius"])
    contact_radius = float(loop["contact"])
    threshold = float(loop["cov_target"])
    block_epsilon = float(loop.get("block_eps", "0.01"))
    frontier_every = int(loop["frontier_every"])
    decay_trail, decay_density = float(loop["decay_explore"]), float(loop["decay_density"])
    weights = (float(loop["w_front"]), float(loop["w_explore"]), float(loop["w_density"]))
    if method == "frontier":
        weights = (weights[0], 0.0, 0.0)
    elif method in ("mmpf", "alloc"):
        weights = (weights[0], 0.0, weights[2])
    tangent = float(policy["w_tangent"]) if method == "flow" else 0.0
    max_wheel_speed = float(policy["max_speed"]) / 100.0
    neighbor_radius = float(policy["nbr_range"])
    repulsion = float(policy["w_nbr"])
    obstacle_weight = float(policy["w_obs"])
    guide_weight = float(policy["w_guide"])
    assert float(policy["throttle_k"]) == 0 and float(loop.get("fail", "0")) == 0
    assert world.walls.shape == truth.shape and reachable.any()

    agents = spawn(world, low, high, seed, attempts, count)
    scenario = w.Scenario(
        world, agents, dt=dt, steps=max_steps, max_speed=max_wheel_speed,
        max_turn_rate=2 * max_wheel_speed / WHEEL_TRACK, move_before_turn=True,
        min_separation_m=2 * BODY_RADIUS, stop_on_all_found=False,
        neighbor_topology=LocalLinks(neighbor_radius, world.walls, world.cell), neighbor_mode="relative",
    )
    # The per-agent callback receives WaspNest's body-frame neighbor samples.
    vector = np.zeros((count, 2))

    def factory(agent_id, rng):
        index = int(agent_id.removeprefix("fb"))

        def drive(observation):
            vx, vy = vector[index]
            for neighbor in observation.relative_neighbors:
                if 1e-3 < neighbor.range_m < neighbor_radius:
                    weight = 1 - neighbor.range_m / neighbor_radius
                    cosine, sine = math.cos(neighbor.bearing_rad), math.sin(neighbor.bearing_rad)
                    vx -= repulsion * weight * cosine
                    vy -= repulsion * weight * sine
                    vx += tangent * weight * sine
                    vy -= tangent * weight * cosine
            if math.hypot(vx, vy) < 1e-4:
                return w.Action(speed=0.3 * max_wheel_speed, scan=False)
            error = math.atan2(vy, vx)
            base = max_wheel_speed * max(0.0, math.cos(error))
            turn = max_wheel_speed * math.tanh(2 * error)
            left = max(-max_wheel_speed, min(max_wheel_speed, base - turn))
            right = max(-max_wheel_speed, min(max_wheel_speed, base + turn))
            return w.Action(speed=(left + right) / 2,
                            heading=observation.self_state.heading + dt * (right - left) / WHEEL_TRACK,
                            scan=False)

        return drive

    engine = FootBotSimulation if native_observations else BatchedFootBotSimulation
    simulation = engine(scenario, factory, seed=seed)
    simulation.avoidance = neighbor_radius, repulsion, tangent
    grid = np.full(truth.shape, -1, dtype=np.int8)
    trail = np.zeros(truth.shape, dtype=np.float32)
    density = np.zeros_like(trail)
    visited, contacts, changed = 0, 0, 1
    path_length, blocked = 0.0, 0
    total = int(reachable.sum())
    ordered_ids = np.array([int(a.id.removeprefix("fb")) for a in simulation.snapshot.agents])
    poses = np.array([(a.x, a.y, a.heading) for a in simulation.snapshot.agents])
    regions = np.empty((0, *truth.shape), dtype=np.int32)
    assigned = np.full(count, -1)
    trajectory = [poses[:, :2].copy()] if trace_dir else None
    coarse = max(1, int(loop.get("coarse", "8")))
    # Source ordering is sense/deposit, drive, then score tick-end contacts and coverage.
    for step in range(max_steps):
        discovered, updated = reveal(grid, truth, reachable, trail, density, poses, score_cell,
                                     sensing_radius, decay_trail, decay_density)
        visited += discovered
        changed += updated
        if step % frontier_every == 0:
            if changed:
                frontier = frontier_distances(grid)
                if method == "alloc":
                    regions = allocation_fields(grid, frontier, coarse)
                changed = 0
            if method == "alloc":
                assigned = allocate(regions, poses, score_cell)
        local_vectors = (guide_weight * guidance(frontier, trail, density, poses, score_cell, *weights,
                                                 regions, assigned)
                         + obstacle_weight * proximity(world.walls, world.cell, poses))
        if native_observations:
            vector[ordered_ids] = local_vectors
        else:
            simulation.benchmark_poses, simulation.benchmark_vectors = poses, local_vectors
        snapshot = simulation.step()
        last = poses
        poses = np.array([(a.x, a.y, a.heading) for a in snapshot.agents])
        if trajectory is not None:
            trajectory.append(poses[:, :2].copy())
        if step:
            displacements = np.hypot(poses[:, 0] - last[:, 0], poses[:, 1] - last[:, 1])
            path_length += float(displacements.sum())
        if step >= warmup:
            contacts += len(pairs_within(poses, contact_radius))
            if step:
                blocked += int(np.count_nonzero(displacements < block_epsilon))
        if visited / total >= threshold:
            break

    reached = visited / total >= threshold
    measured = max(1, snapshot.step - warmup)
    if trace_dir:
        np.savez_compressed(trace_dir / f"{row['map']}-{method}-{count}-{seed}.npz",
                            xy=np.asarray(trajectory), walls=world.walls, truth=truth,
                            cell=score_cell, radius=sensing_radius)
    return {
        "map": row["map"], "method": method, "N": count, "seed": seed,
        "Tcover": snapshot.step if reached else None,
        "ticks": snapshot.step, "coverage": visited / total, "reachable_cells": total,
        "contacts_r_100": contacts * 100 / (measured * count),
        "congestion": blocked / (measured * count), "path_per_area": path_length / max(1, visited),
        "throughput": visited / snapshot.step,
        "contact_pair_ticks": contacts, "waspnest_version": w.__version__,
    }


def read_reference(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    keys = {trial_key(row) for row in rows}
    if not rows or len(keys) != len(rows):
        raise ValueError("Expected unique map, method, size and seed rows")
    return rows


def trial_key(row):
    return row["map"], row["method"], int(row["N"]), int(row["seed"])


def prepare_maps(reference, maps, generator, config_dir, dataset, tick_cap):
    config_dir.mkdir(parents=True, exist_ok=True)
    extension = "json" if dataset == "houseexpo" else "xml"
    for map_id, count in sorted({(row["map"], int(row["N"])) for row in reference}):
        path = config_dir / f"{map_id}-{count}.argos"
        if path.exists():
            continue
        paths = sorted(maps.glob(f"{map_id}*.{extension}"))
        if len(paths) != 1:
            raise ValueError(f"Expected one {extension} plan for {map_id}, found {len(paths)}")
        subprocess.run(
            [sys.executable, str(generator), "--" + extension, str(paths[0]), "--n", str(count),
             "--method", "flow", "--w_nbr", "2.0", "--nbr_range", "0.6", "--w_obs", "1.5",
             "--sense", "1.5", "--max_ticks", str(tick_cap), "--argos", str(path)],
            check=True, stdout=subprocess.DEVNULL,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="The authors' sweep CSV or a chosen subset")
    parser.add_argument("--dataset", choices=("houseexpo", "kth"), default="houseexpo")
    parser.add_argument("--configs", type=Path, required=True, help="Directory for the authors' generated XML")
    parser.add_argument("--maps", type=Path, help="Extracted floor plans, to prepare the XML")
    parser.add_argument("--generator", type=Path, help="The authors' gen_houseexpo.py or gen_kth.py")
    parser.add_argument("--tick-cap", type=int, help="Override the campaign cap when preparing XML")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--map-id", nargs="+", help="Run only the specified map IDs")
    parser.add_argument("--seeds", nargs="+", type=int, help="Run only the specified reference seeds")
    parser.add_argument("--sizes", nargs="+", type=int)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--trace-dir", type=Path, help="Save positions at each tick for the selected runs")
    parser.add_argument("--trace-case", nargs=3, metavar=("MAP", "N", "SEED"),
                        help="Capture traces only for this map, swarm size and seed")
    parser.add_argument("--native-observations", action="store_true",
                        help="Construct individual WaspNest observations instead of batching deterministic steering")
    parser.add_argument("--resume", action="store_true", help="Skip completed keys already in the output CSV")
    parser.add_argument("--output", type=Path, help="CSV storing matched reference and WaspNest results")
    args = parser.parse_args()
    if (args.generator is None) != (args.maps is None):
        parser.error("--generator and --maps must be provided together")
    reference = read_reference(args.reference)
    selected = sorted((row for row in reference if (not args.map_id or row["map"] in args.map_id)
                       and (not args.seeds or int(row["seed"]) in args.seeds)
                       and (not args.sizes or int(row["N"]) in args.sizes)
                       and row["method"] in args.methods),
                      key=lambda row: (int(row["seed"]), int(row["N"]), row["map"], row["method"]))
    if not selected:
        parser.error("no reference trials match the selection")
    if args.generator:
        cap = args.tick_cap or (16000 if args.dataset == "houseexpo" else 20000)
        prepare_maps(selected, args.maps, args.generator, args.configs, args.dataset, cap)
    if args.prepare_only:
        return
    if not args.output or args.workers < 1:
        parser.error("provide --output and a positive --workers count")
    if args.trace_case and not args.trace_dir:
        parser.error("provide --trace-dir with --trace-case")

    def arguments(row):
        path = args.configs / f"{row['map']}-{row['N']}.argos"
        if not path.exists() and int(row["N"]) == 64:
            path = args.configs / f"{row['map']}.argos"
        if not path.is_file():
            parser.error(f"Missing generated experiment {path}")
        trace = args.trace_dir if not args.trace_case or args.trace_case == [row["map"], row["N"], row["seed"]] else None
        return path, row, trace, args.native_observations

    existing = set()
    if args.resume and args.output.is_file() and args.output.stat().st_size:
        existing = {trial_key(row) for row in read_reference(args.output)}
    tasks = [(row, arguments(row)) for row in selected if trial_key(row) not in existing]
    if args.trace_dir:
        args.trace_dir.mkdir(parents=True, exist_ok=True)
    with args.output.open("a" if args.resume else "x", newline="", encoding="utf-8") as stream:
        writer = None

        def record(row, result):
            nonlocal writer
            fields = ("Tcover", "ticks", "coverage", "contacts_r_100", "congestion", "path_per_area", "throughput")
            comparison = {**result, **{f"argos_{key}": row.get(key, "") for key in fields}}
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(comparison))
                if not existing:
                    writer.writeheader()
            writer.writerow(comparison)
            stream.flush()

        if args.workers == 1:
            for row, task in tasks:
                record(row, run_trial(*task))
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                pending = {pool.submit(run_trial, *task): row for row, task in tasks}
                for future in as_completed(pending):
                    record(pending[future], future.result())
    print(json.dumps({"runs": len(tasks), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
