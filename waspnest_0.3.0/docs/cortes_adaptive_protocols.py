"""Tick-based reconstruction of Cortes et al. (2004), Section IV-B/C.

Uniform density on a unit square, four agents, independent local schedules,
ideal observations and reliable one-tick delivery. The exact polygon moments
are controller/evaluator mathematics; only WaspNest moves agents, determines
neighbors, filters radio range, and delivers packets. Section IV gives a
convergence result, not numerical reference trajectories for these protocols.
"""
import argparse
from collections import deque
from hashlib import sha256
import json
import math
from pathlib import Path
import random
import sys

DOMAIN = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
EPS = 1e-10


def cell(p, peers):
    """Intersect the square with the perpendicular-bisector half planes."""
    poly = list(DOMAIN)
    for q in peers:
        dx, dy = q[0] - p[0], q[1] - p[1]
        mid = (dx * dx + dy * dy) / 2
        if mid == 0:
            continue
        def side(v):
            return (v[0] - p[0]) * dx + (v[1] - p[1]) * dy - mid
        clipped = []
        for a, b in zip(poly, poly[1:] + poly[:1]):
            fa, fb = side(a), side(b)
            if (fa <= 0) != (fb <= 0):
                t = fa / (fa - fb)
                clipped.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            if fb <= 0:
                clipped.append(b)
        poly = clipped
        if not poly:
            break
    return poly


def certificate(p, poly):
    # Using the full domain instead of its intersection with a disk yields a
    # conservative sufficient radius: an unseen peer cannot cut this cell.
    return max(2 * max(math.dist(p, q) for q in poly), EPS) + EPS


def moments(p, poly):
    """Area, centroid, integral of squared distance from p (uniform density)."""
    area2 = mx = my = moment = 0.
    for a, b in zip(poly, poly[1:] + poly[:1]):
        cross = a[0] * b[1] - b[0] * a[1]
        area2 += cross
        mx += (a[0] + b[0]) * cross
        my += (a[1] + b[1]) * cross
        moment += cross * (a[0]**2 + a[0]*b[0] + b[0]**2 + a[1]**2 + a[1]*b[1] + b[1]**2)
    area = area2 / 2
    if area <= EPS:
        return 0., p, 0.
    c = mx / (3 * area2), my / (3 * area2)
    cost = moment / 12 - 2 * area * (p[0]*c[0] + p[1]*c[1]) + area * (p[0]**2 + p[1]**2)
    return area, c, cost


def xy(pose):
    return pose.x, pose.y


def velocity(position, centroid, gain):
    dx, dy = gain * (centroid[0] - position[0]), gain * (centroid[1] - position[1])
    return min(1., math.hypot(dx, dy)), math.atan2(dy, dx)


def evaluate(agents):
    points = [xy(p) for p in agents]
    cost = residual = 0.
    for i, p in enumerate(points):
        _, c, j = moments(p, cell(p, points[:i] + points[i+1:]))
        cost += j
        residual = max(residual, math.dist(p, c))
    return cost, residual


def run(w, mode, seed, horizon, dt, small_radius):
    rng = random.Random(seed)
    centers = ((.25, .25), (.75, .25), (.25, .75), (.75, .75))
    agents = tuple(w.AgentState(str(i), x + rng.uniform(-.17, .17), y + rng.uniform(-.17, .17))
                   for i, (x, y) in enumerate(centers))
    # Section IV initializes every agent with the initial deployment. No live
    # evaluator poses are ever accessed from policy code.
    initial = {a.id: xy(a) for a in agents}
    counters = dict(expansions=0, contractions=0, certificates=0, requests=0,
                    replies=0, monitoring_events=0, control_updates=0)
    final_radii = {}
    n = len(agents)

    def factory(agent_id, rng):
        p0 = initial[agent_id]
        poly = cell(p0, [p for j, p in initial.items() if j != agent_id])
        radius = small_radius if small_radius is not None else certificate(p0, poly)
        final_radii[agent_id] = radius
        next_info = int(agent_id)
        next_control = int(agent_id)
        move_until = 0
        command = (0., 0.)
        old_peers, weights = {}, {}
        reply_queue = deque()
        request_id = None
        deadline = -1
        replies = {}
        serial = 0

        def adjust(required):
            nonlocal radius
            if required > radius + EPS:
                counters["expansions"] += 1
            elif required < radius - EPS:
                counters["contractions"] += 1
            radius = required
            final_radii[agent_id] = radius

        def act(o):
            nonlocal poly, next_info, next_control, move_until, command
            nonlocal old_peers, weights, request_id, deadline, replies, serial
            p = xy(o.self_state)
            if mode == "I":
                # A requester remains stationary while collecting replies. A
                # bounded reply window accounts for the one-packet-per-tick API.
                for message in o.inbox:
                    kind, q = json.loads(message.text)
                    if kind == "request":
                        reply_queue.append((message.sender, message.request_id, tuple(q)))
                    elif kind == "reply" and message.request_id == request_id:
                        replies[message.sender] = tuple(q)
                if request_id is not None and o.step >= deadline:
                    poly = cell(p, replies.values())
                    required = certificate(p, poly)
                    inadequate = required > radius + EPS
                    adjust(required)
                    request_id = None
                    if inadequate:
                        next_info = o.step
                    else:
                        counters["certificates"] += 1
                        next_info = o.step + rng.randint(12, 20)
                        next_control = o.step
                payload = audience = correlation = radio_radius = None
                if reply_queue:
                    peer, correlation, q = reply_queue.popleft()
                    payload = json.dumps(["reply", p], separators=(",", ":"))
                    audience = peer
                    # nextafter absorbs subtraction/coordinate roundoff at
                    # the closed range boundary, not an extra range model.
                    radio_radius = math.nextafter(math.dist(p, q), math.inf)
                    counters["replies"] += 1
                elif request_id is None and o.step >= next_info:
                    serial += 1
                    request_id = correlation = f"{agent_id}:{serial}"
                    replies = {}
                    deadline = o.step + n + 3
                    payload = json.dumps(["request", p], separators=(",", ":"))
                    radio_radius = radius
                    counters["requests"] += 1
                if request_id is not None or o.step >= next_info:
                    speed, heading = 0., command[1]
                else:
                    if o.step >= next_control:
                        mass, c, _ = moments(p, poly)
                        command = velocity(p, c, mass)
                        next_control = o.step + rng.randint(4, 8)
                        move_until = o.step + 3
                        counters["control_updates"] += 1
                    speed, heading = command if o.step < move_until else (0., command[1])
                return w.Action(speed=speed, heading=heading, scan=False, broadcast=payload,
                                broadcast_radius_m=radio_radius, recipient_ids=audience,
                                request_id=correlation)

            # Algorithm II: the simulator supplies only the current finite
            # radius's observations. Expand across ticks until certified.
            peers = {q.id: xy(q) for q in o.neighbors}
            poly = cell(p, peers.values())
            required = certificate(p, poly)
            inadequate = required > o.neighbor_radius_m + EPS
            adjust(required)
            if inadequate:
                old_peers = peers
                return w.Action(scan=False, neighbor_radius_m=radius)
            counters["certificates"] += 1
            new_weights = {}
            for j, q in peers.items():
                dx, dy = q[0] - p[0], q[1] - p[1]
                mid = (dx*dx + dy*dy) / 2
                neighbor = sum(abs((v[0]-p[0])*dx + (v[1]-p[1])*dy - mid) <= EPS
                               for v in poly) >= 2
                active = j in old_peers and math.dist(q, old_peers[j]) > EPS
                new_weights[j] = 3 if neighbor and active else 1 if neighbor else 0
            warning = any(v >= weights.get(j, 0) + 2 for j, v in new_weights.items())
            scheduled = o.step >= next_control
            if scheduled or (warning and o.step < move_until):
                _, c, _ = moments(p, poly)
                command = velocity(p, c, 1.)
                counters["control_updates"] += 1
                if scheduled:
                    next_control = o.step + rng.randint(4, 8)
                    move_until = o.step + 3
                else:
                    counters["monitoring_events"] += 1
            weights, old_peers = new_weights, peers
            speed, heading = command if o.step < move_until else (0., command[1])
            return w.Action(speed=speed, heading=heading, scan=False, neighbor_radius_m=radius)
        return act

    profiles = tuple(w.AgentProfile(a.id, neighbor_radius_m=(
        small_radius if small_radius is not None else
        certificate(xy(a), cell(xy(a), [xy(b) for b in agents if b.id != a.id]))))
                     for a in agents) if mode == "II" else ()
    scenario = w.Scenario(w.World(1, 1), agents, dt=dt, steps=round(horizon/dt),
                          max_speed=1., max_turn_rate=math.pi/dt, stop_on_all_found=False,
                          neighbor_topology=w.Complete() if mode == "II" else None,
                          profiles=profiles,
                          communication=w.Network(w.Complete(), radius_m=0.) if mode == "I" else None)
    sim = w.Simulation(scenario, factory, seed)
    first_cost, first_residual = evaluate(sim.agents)
    cost_trace = [[0., first_cost, first_residual]]
    attempt_count = delivered_count = 0
    for _ in range(scenario.steps):
        frame = sim.step()
        attempt_count += len(frame.attempts)
        delivered_count += len(frame.delivered_messages)
        if frame.step % max(1, round(1/dt)) == 0 or frame.step == scenario.steps:
            cost, residual = evaluate(frame.agents)
            cost_trace.append([frame.time_s, cost, residual])
    final_cost, residual = evaluate(sim.agents)
    return dict(protocol=mode, seed=seed, dt=dt, horizon=horizon, initial=initial,
                initial_radius_override=small_radius, initial_cost=first_cost,
                final_cost=final_cost, cost_reduction_pct=100*(1-final_cost/first_cost),
                quadrant_reference_cost=1/24, final_centroid_residual=residual,
                final_positions={a.id: xy(a) for a in sim.agents},
                final_radii=final_radii, attempts=attempt_count, delivered=delivered_count,
                **counters, trace=cost_trace)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--horizon", type=float, default=300.)
    parser.add_argument("--dt", type=float, default=.05)
    parser.add_argument("--initial-radius", type=float,
                        help="Optional deliberately small initial radius to stress expansion")
    args = parser.parse_args()
    if args.initial_radius is not None and not math.isfinite(args.initial_radius):
        parser.error("initial radius must be finite")
    if args.initial_radius is not None and args.initial_radius <= 0:
        parser.error("initial radius must be positive")
    wheel = args.wheel.resolve()
    digest = sha256(wheel.read_bytes()).hexdigest()
    sys.path.insert(0, str(wheel))
    import waspnest as w
    assert str(w.__file__).startswith(str(wheel)), w.__file__
    results = []
    for mode in ("I", "II"):
        row = run(w, mode, args.seed, args.horizon, args.dt, args.initial_radius)
        results.append(row)
        print({k: v for k, v in row.items() if k not in ("trace", "initial", "final_positions")}, flush=True)
    assert sha256(wheel.read_bytes()).hexdigest() == digest
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(version=w.__version__, wheel_sha256=digest,
                                           results=results), indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
