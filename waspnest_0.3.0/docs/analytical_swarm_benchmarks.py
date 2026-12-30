"""Analytical multi-robot benchmarks against the unchanged dev6 wheel.

Paper controllers and measurement-only evaluators live here, not in WaspNest.
Run from the project's package directory:
    python -B docs/analytical_swarm_benchmarks.py --output build/analytical-swarm-results.json
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
from random import Random
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--wheel", type=Path, default=Path(__file__).resolve().parents[1] / "dist" / "waspnest-0.2.0.dev6-py3-none-any.whl")
parser.add_argument("--output", type=Path)
parser.add_argument("--study", choices=("all", "pursuit", "coverage"), default="all")
args = parser.parse_args()
wheel = args.wheel.resolve()
digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
sys.path.insert(0, str(wheel))
import waspnest as w

assert str(w.__file__).startswith(str(wheel)), w.__file__


def wrap(x):
    return math.atan2(math.sin(x), math.cos(x))


def pursuit(n, d, dt, seed, perturbation):
    """Marshall et al. (2004), Eq. 7, Thm. 5 and Cor. 2.
    Each robot only reads its successor's body-relative bearing from WaspNest.
    """
    gain, speed, horizon = 3., 3., 200. if d > 1 else 40.
    alpha = math.pi*d/n
    radius = speed/(gain*alpha)
    # Map the continuous unicycle to WaspNest's old-heading Euler movement.
    # At exact discrete steady state omega = gain*(alpha - omega*dt/2).
    omega_dt = gain*alpha/(1 + gain*dt/2)
    radius_dt = speed*dt/(2*math.sin(omega_dt*dt/2))
    rng = Random(seed)
    agents = []
    for i in range(n):
        theta = math.tau*d*i/n
        radial = radius*(1 + rng.uniform(-perturbation, perturbation))
        phase = theta + rng.uniform(-perturbation, perturbation)
        agents.append(w.AgentState(str(i), 100+radial*math.cos(phase),
                                   100+radial*math.sin(phase),
                                   theta+math.pi/2+rng.uniform(-perturbation, perturbation)))

    def policy(agent_id, rng):
        def act(o):
            assert len(o.relative_neighbors) == 1 and not o.neighbors
            assert o.relative_neighbors[0].id == str((int(agent_id)+1)%n)
            bearing = o.relative_neighbors[0].bearing_rad
            return w.Action(speed=speed, heading=o.self_state.heading + gain*bearing*o.dt, scan=False)
        return act

    graph = w.FixedGraph(tuple((str(i), str((i+1)%n)) for i in range(n)), directed=True)
    steps = round(horizon/dt)
    scenario = w.Scenario(w.World(200, 200), tuple(agents), dt=dt, steps=steps,
                          max_speed=speed, max_turn_rate=gain*math.pi,
                          move_before_turn=True, neighbor_topology=graph,
                          neighbor_mode="relative", stop_on_all_found=False)
    sim = w.Simulation(scenario, policy, seed=seed)
    tail = []
    initial = None
    for tick in range(steps+1):
        poses = sim.snapshot.agents if tick == 0 else sim.step().agents
        cx = sum(p.x for p in poses)/n
        cy = sum(p.y for p in poses)/n
        radii = [math.hypot(p.x-cx, p.y-cy) for p in poses]
        edge_lengths = []
        bearing_errors = []
        for i, p in enumerate(poses):
            q = poses[(i+1)%n]
            edge_lengths.append(math.hypot(q.x-p.x, q.y-p.y))
            bearing_errors.append(abs(wrap(math.atan2(q.y-p.y, q.x-p.x)-p.heading-(alpha-omega_dt*dt/2))))
        mean_radius = sum(radii)/n
        record = (mean_radius, max(abs(r-radius_dt) for r in radii),
                  max(abs(e-2*radius_dt*math.sin(alpha)) for e in edge_lengths),
                  max(bearing_errors))
        if tick == 0:
            initial = record
        if tick >= steps-round(5/dt):
            tail.append(record)
    observed = sum(row[0] for row in tail)/len(tail)
    return dict(robots=n, winding=d, seed=seed, perturbation=perturbation, dt_s=dt, speed_mps=speed,
                gain_per_s=gain, horizon_s=horizon, predicted_radius_m=radius,
                discrete_radius_m=radius_dt, measured_tail_radius_m=observed,
                continuous_radius_error_pct=100*abs(observed-radius)/radius,
                max_discrete_tail_radius_error_m=max(row[1] for row in tail),
                max_discrete_tail_edge_error_m=max(row[2] for row in tail),
                max_discrete_tail_bearing_error_rad=max(row[3] for row in tail),
                initial_max_discrete_radius_error_m=initial[1])


def clip(poly, dx, dy):
    """Clip a CCW cell relative to its generator by the peer's bisector."""
    if not poly:
        return []
    b = (dx*dx+dy*dy)/2
    out = []
    prev = poly[-1]
    fp = prev[0]*dx + prev[1]*dy - b
    for cur in poly:
        fc = cur[0]*dx + cur[1]*dy - b
        if (fp <= 0) != (fc <= 0):
            t = fp/(fp-fc)
            out.append((prev[0]+t*(cur[0]-prev[0]), prev[1]+t*(cur[1]-prev[1])))
        if fc <= 0:
            out.append(cur)
        prev, fp = cur, fc
    return out


def cell(x, y, peers, width, height):
    poly = [(-x,-y), (width-x,-y), (width-x,height-y), (-x,height-y)]
    for px, py in peers:
        poly = clip(poly, px-x, py-y)
    return poly


def moments(poly):
    """Uniform cell area, centroid offset and squared-distance integral."""
    cross_sum = cx = cy = m2 = 0.
    for (ax, ay), (bx, by) in zip(poly, poly[1:]+poly[:1]):
        cross = ax*by-ay*bx
        cross_sum += cross
        cx += (ax+bx)*cross
        cy += (ay+by)*cross
        m2 += cross*(ax*ax+ay*ay+ax*bx+ay*by+bx*bx+by*by)
    assert cross_sum > 0, poly
    return cross_sum/2, cx/(3*cross_sum), cy/(3*cross_sum), m2/12


def coverage(n, seed):
    """Cortes et al. (2004), Prop. III.3 / discrete Lloyd descent.
    Each robot constructs its Voronoi cell from its WaspNest range-limited peers.
    Independent scorer uses every pose and exact polygon moments.
    """
    width, height, dt, steps = 10*n, 8., .5, 1400
    gain = 1.
    rng = Random(seed)
    agents = tuple(w.AgentState(str(i), 10*(i+.5)+rng.uniform(-3., 3.),
                                height/2+rng.uniform(-2., 2.)) for i in range(n))

    def policy(agent_id, rng):
        def act(o):
            p = o.self_state
            _, dx, dy, _ = moments(cell(p.x, p.y, [(q.x, q.y) for q in o.neighbors], width, height))
            return w.Action(speed=gain*math.hypot(dx,dy), heading=math.atan2(dy,dx), scan=False)
        return act

    scenario = w.Scenario(w.World(width, height), agents, dt=dt, steps=steps,
                          max_speed=100., max_turn_rate=math.pi/dt, neighbor_topology=w.Complete(), neighbor_radius_m=24.,
                          stop_on_all_found=False)
    sim = w.Simulation(scenario, policy, seed=seed)
    previous = None
    max_increase = 0.
    area_error = 0.
    update_error = 0.
    predicted_positions = None
    for k in range(steps+1):
        poses = sim.snapshot.agents if k == 0 else sim.step().agents
        if predicted_positions is not None:
            update_error = max(update_error, max(math.hypot(p.x-predicted_positions[p.id][0], p.y-predicted_positions[p.id][1]) for p in poses))
        predicted_positions = {}
        total = area = residual = 0.
        for p in poses:
            a, dx, dy, m2 = moments(cell(p.x, p.y, [(q.x,q.y) for q in poses if q.id != p.id], width,height))
            predicted_positions[p.id] = (p.x+dt*gain*dx,p.y+dt*gain*dy)
            area += a
            total += m2
            residual = max(residual, math.hypot(dx,dy))
        cost = total/(width*height)
        area_error = max(area_error, abs(area-width*height))
        if previous is None:
            initial = cost
        else:
            max_increase = max(max_increase, cost-previous)
        previous = cost
    truth = (10**2+height**2)/12
    position_error = max(math.hypot(p.x-10*(int(p.id)+.5),p.y-height/2) for p in poses)
    return dict(robots=n, seed=seed, dt_s=dt, horizon_s=steps*dt, width_m=width,height_m=height,
                initial_cost_m2=initial, predicted_equilibrium_cost_m2=truth, measured_cost_m2=cost,
                relative_cost_error_pct=100*abs(cost-truth)/truth,
                max_centroid_residual_m=residual, max_analytical_pose_error_m=position_error,
                max_one_tick_cost_increase_m2=max_increase, max_partition_area_error_m2=area_error,
                max_local_vs_full_update_error_m=update_error)


results = dict(version=w.__version__, wheel_sha256=digest, pursuit=[], coverage=[])
if args.study in ("all", "pursuit"):
    for n,d in ((5,1),(7,1),(7,2)):
        for dt in (.02,.01):
            for perturbation, seed in ((.01,11),(.01,29),(.15,11)):
                row = pursuit(n,d,dt,seed,perturbation)
                results["pursuit"].append(row)
                print("pursuit", n,d,dt,perturbation,seed,row["measured_tail_radius_m"],row["max_discrete_tail_radius_error_m"],flush=True)
if args.study in ("all", "coverage"):
    for n in (4,8,12):
        for seed in (11,29):
            row = coverage(n,seed)
            results["coverage"].append(row)
            print("coverage", n,seed,row["measured_cost_m2"],row["max_analytical_pose_error_m"],flush=True)

assert hashlib.sha256(wheel.read_bytes()).hexdigest() == digest
if args.output:
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2)+"\n",encoding="utf-8")
else:
    print(json.dumps(results,indent=2))



