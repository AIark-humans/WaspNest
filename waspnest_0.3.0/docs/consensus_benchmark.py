"""Six-agent average-consensus benchmark, with no external planner."""
import argparse, hashlib, json, math, pathlib, sys
p=argparse.ArgumentParser()
p.add_argument('--wheel',type=pathlib.Path)
args=p.parse_args()
wheel_hash=None
if args.wheel:
    wheel_hash=hashlib.sha256(args.wheel.read_bytes()).hexdigest()
    sys.path.insert(0,str(args.wheel.resolve()))
import waspnest as w
dt=.05
steps=20
n=6
mid=20.
agents=tuple(w.AgentState(str(i),mid+math.cos(math.tau*i/n),mid+math.sin(math.tau*i/n),math.tau*i/n+math.pi) for i in range(n))
def policy(agent_id,rng):
    def act(o):
        x,y=o.self_state.x,o.self_state.y
        vx=sum(a.x-x for a in o.neighbors); vy=sum(a.y-y for a in o.neighbors)
        return w.Action(speed=math.hypot(vx,vy),heading=math.atan2(vy,vx),scan=False)
    return act
def run(name,topology,lam):
    world=w.World(40.,40.)
    sim=w.Simulation(w.Scenario(world,agents,dt=dt,steps=steps,max_speed=10.,max_turn_rate=math.tau/dt,neighbor_topology=topology),policy)
    errors=[]; drifts=[]
    factor=1-dt*lam
    for k in range(steps+1):
        xs=sim.snapshot.agents if k==0 else sim.step().agents
        radius=factor**k
        errors.extend(math.dist((a.x,a.y),(mid+(b.x-mid)*radius,mid+(b.y-mid)*radius)) for a,b in zip(xs,agents))
        drifts.append(math.hypot(sum(a.x for a in xs)/n-mid,sum(a.y for a in xs)/n-mid))
    return dict(graph=name,predicted_rms_radius=radius,observed_rms_radius=math.sqrt(sum((a.x-mid)**2+(a.y-mid)**2 for a in xs)/n),max_pose_error=max(errors),max_centroid_drift=max(drifts))
rows=[run('ring',w.FixedGraph(tuple((str(i),str((i+1)%n)) for i in range(n))),1.),run('complete',w.Complete(),6.)]
assert all(r['max_pose_error']<1e-10 and r['max_centroid_drift']<1e-10 for r in rows),rows
print(json.dumps(dict(version=w.__version__,wheel_sha256=wheel_hash,dt=dt,ticks=steps,rows=rows),indent=2))
