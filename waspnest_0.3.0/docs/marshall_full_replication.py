"""Marshall, Broucke & Francis (2004): numerical trajectories and local stability.
All motion and observations use the original wheel. NumPy evaluates the measured
one-step Jacobian, not an alternative trajectory integrator.
"""
import argparse, hashlib, json, math, sys
from pathlib import Path
from random import Random
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--wheel", type=Path, default=Path(__file__).resolve().parents[1]/"dist"/"waspnest-0.2.0.dev6-py3-none-any.whl")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--fine", action="store_true", help="refine stability boundary cases")
parser.add_argument("--part", choices=("all","trajectories","stability","linear","table"), default="all")
args=parser.parse_args()
wheel=args.wheel.resolve()
sha=hashlib.sha256(wheel.read_bytes()).hexdigest()
sys.path.insert(0,str(wheel))
import waspnest as w
assert str(w.__file__).startswith(str(wheel))
CENTER=3. if args.fine else 50.
def wrap(x): return math.atan2(math.sin(x),math.cos(x))
def graph(n): return w.FixedGraph(tuple((str(i),str((i+1)%n)) for i in range(n)),directed=True)
def nonlinear_policy(n,gain,speed):
    def factory(agent_id,rng):
        def policy(o):
            peer,=o.relative_neighbors
            assert peer.id==str((int(agent_id)+1)%n)
            return w.Action(speed=speed,heading=o.self_state.heading+gain*peer.bearing_rad*o.dt,scan=False)
        return policy
    return factory
def sim_for(state,n,gain,speed,dt,steps):
    agents=tuple(w.AgentState(str(i),CENTER+state[i,0],CENTER+state[i,1],state[i,2]) for i in range(n))
    s=w.Scenario(w.World(100,100),agents,dt=dt,steps=steps,max_speed=speed,max_turn_rate=gain*math.pi,
                 move_before_turn=True,neighbor_topology=graph(n),neighbor_mode="relative",stop_on_all_found=False)
    return w.Simulation(s,nonlinear_policy(n,gain,speed))
def read(snap,n):
    byid={p.id:p for p in snap.agents}
    return np.array([(byid[str(i)].x-CENTER,byid[str(i)].y-CENTER,byid[str(i)].heading) for i in range(n)])
def equilibrium(n,d,gain,speed,dt):
    a=math.pi*d/n
    om=gain*a/(1+gain*dt/2)
    r=speed*dt/(2*math.sin(om*dt/2))
    phases=np.arange(n)*2*math.pi*d/n
    return np.column_stack((r*np.cos(phases),r*np.sin(phases),phases+math.pi/2+om*dt/2)),om,r
def classify(state,n,gain,speed,dt):
    p=state[:,:2]
    c=p.mean(axis=0)
    v=p-c
    radii=np.linalg.norm(v,axis=1)
    q=np.roll(p,-1,axis=0)-p
    bearings=np.arctan2(q[:,1],q[:,0])-state[:,2]
    bearings=np.arctan2(np.sin(bearings),np.cos(bearings))
    mean=float(np.mean(bearings))
    if abs(mean)<1e-12: return 0,float(radii.mean()),float("inf")
    d=round(n*abs(mean)*(1+gain*dt/2)/math.pi)
    if not 1<=d<n: return 0,float(radii.mean()),float("inf")
    _,om,r=equilibrium(n,d,gain,speed,dt)
    alpha=math.copysign(om/gain,mean)
    shape_error=max(float(np.max(np.abs(radii-r)))/r,float(np.max(np.abs(bearings-alpha))))
    return d,float(radii.mean()),shape_error
def trajectory(label,n,gain,dt,horizon,seed,d=None):
    rng=Random(seed); speed=1.
    if d is None:
        state=np.array([(rng.uniform(-1,1),rng.uniform(-1,1),rng.uniform(-math.pi,math.pi)) for _ in range(n)])
    else:
        state,_,r=equilibrium(n,d,gain,speed,dt)
        state+=np.array([(rng.uniform(-.20,.20)*r,rng.uniform(-.20,.20)*r,rng.uniform(-.20,.20)) for _ in range(n)])
    steps=round(horizon/dt); sim=sim_for(state,n,gain,speed,dt,steps)
    trace=[]; final_tail=[]
    for i in range(steps+1):
        s=read(sim.snapshot if i==0 else sim.step(),n)
        if i%round(.1/dt)==0 or i==steps:
            trace.append([i*dt,s.tolist()])
        if i>=steps-round(5/dt) and i%round(.1/dt)==0:
            final_tail.append(classify(s,n,gain,speed,dt))
    winding,radius,err=final_tail[-1]
    max_err=max(x[2] for x in final_tail)
    settled=all(x[0]==winding and x[2]<.01 for x in final_tail)
    return dict(figure=label,n=n,k=gain,speed=1.,dt=dt,seed=seed,initial_winding=d,initial=state.tolist(),
                final_winding=winding,final_radius=radius,final_shape_error=err if math.isfinite(err) else None,max_tail_shape_error=max_err if math.isfinite(max_err) else None,
                settled=settled,trace=trace)
def linear(n,seed,dt):
    rng=Random(seed); state=np.array([(rng.uniform(-1,1),rng.uniform(-1,1)) for _ in range(n)])
    agents=tuple(w.AgentState(str(i),CENTER+p[0],CENTER+p[1]) for i,p in enumerate(state))
    def policy(i,rng):
        def act(o):
            q,=o.relative_neighbors
            assert q.id==str((int(i)+1)%n)
            return w.Action(speed=q.range_m,heading=o.self_state.heading+q.bearing_rad,scan=False)
        return act
    horizon=30; sim=w.Simulation(w.Scenario(w.World(100,100),agents,dt=dt,steps=round(horizon/dt),max_speed=100,
        max_turn_rate=math.pi/dt,neighbor_topology=graph(n),neighbor_mode="relative",stop_on_all_found=False),policy)
    # Reference: discrete eigenvalues 1+dt*(exp(2*pi*j*m/n)-1); continuous exp(t lambda).
    z=state[:,0]+1j*state[:,1]; coeff=np.fft.fft(z); lam=np.exp(2j*math.pi*np.arange(n)/n)-1
    max_e=max_c=centroid_drift=0.
    for tick in range(round(horizon/dt)+1):
        p=read(sim.snapshot if tick==0 else sim.step(),n); actual=p[:,0]+1j*p[:,1]
        discrete=np.fft.ifft(coeff*(1+dt*lam)**tick)
        continuous=np.fft.ifft(coeff*np.exp(tick*dt*lam))
        max_e=max(max_e,float(np.max(np.abs(actual-discrete))))
        max_c=max(max_c,float(np.max(np.abs(actual-continuous))))
        centroid_drift=max(centroid_drift,abs(actual.mean()-z.mean()))
    return dict(n=n,dt=dt,seed=seed,max_discrete_error=max_e,max_continuous_error=max_c,centroid_drift=centroid_drift,
                final_max_distance_to_centroid=float(np.max(np.abs(actual-z.mean()))))
def stability(n,d,dt):
    gain=4.; speed=1.
    q,om,r=equilibrium(n,d,gain,speed,dt)
    m=3*n
    # Centered finite differences of a complete WaspNest Simulation.step.
    # Rotating reference frame removes common orbit rotation; ignore 3 rigid-body modes.
    cos,sin=math.cos(om*dt),math.sin(om*dt)
    rot=np.array([[cos,-sin],[sin,cos]]) # row vectors times rot rotates back
    def mapped(a):
        s=read(sim_for(a,n,gain,speed,dt,1).step(),n)
        s[:,:2]=s[:,:2]@rot
        s[:,2]-=om*dt
        s[:,2]=q[:,2]+np.arctan2(np.sin(s[:,2]-q[:,2]),np.cos(s[:,2]-q[:,2]))
        return s.flatten()
    y=mapped(q); residual=float(np.max(np.abs(y-q.flatten())))
    assert residual<1e-9,(n,d,dt,residual)
    jac=np.empty((m,m)); eps=1e-4 if args.fine else 1e-5
    for j in range(m):
        dx=np.zeros(m);dx[j]=eps
        jac[:,j]=(mapped(q+dx.reshape(n,3))-mapped(q-dx.reshape(n,3)))/(2*eps)
    ev=list(np.linalg.eigvals(jac))
    for target in (1+0j,np.exp(1j*om*dt),np.exp(-1j*om*dt)):
        ev.pop(min(range(len(ev)),key=lambda j:abs(ev[j]-target)))
    growth=float(np.log(max(abs(v) for v in ev))/dt)
    expected=d==1 or (d==2 and n>=4) or (d==3 and n>=10) or (d==4 and n>=21) or (d==5 and n>=54)
    # Independent continuous-time rotating-frame linearization of Eq. 7.
    alpha=math.pi*d/n; omega=gain*alpha; radius=speed/omega
    phases=np.arange(n)*2*math.pi*d/n
    pos=np.column_stack((radius*np.cos(phases),radius*np.sin(phases)))
    mat=np.zeros((m,m))
    for i in range(n):
        j=(i+1)%n; ii=3*i; jj=3*j
        mat[ii,ii+1]=omega;mat[ii+1,ii]=-omega
        mat[ii,ii+2]=-speed*math.cos(phases[i]);mat[ii+1,ii+2]=-speed*math.sin(phases[i])
        v=pos[j]-pos[i]; grad=np.array([-v[1],v[0]])/(v@v)
        mat[ii+2,ii:ii+2]=-gain*grad;mat[ii+2,jj:jj+2]+=gain*grad;mat[ii+2,ii+2]=-gain
    cev=list(np.linalg.eigvals(mat))
    for target in (0j,1j*omega,-1j*omega):
        cev.pop(min(range(len(cev)),key=lambda j:abs(cev[j]-target)))
    continuous_growth=float(max(v.real for v in cev))
    return dict(n=n,d=d,dt=dt,expected_stable=expected,measured_stable=growth<0,max_growth_per_s=growth,
                continuous_growth_per_s=continuous_growth,
                equilibrium_residual=residual,match=(growth<0)==expected)
def table_case(n,d,dt):
    """Use the paper's block-circulant symmetry to measure only two 3x3 blocks
    of the local WaspNest one-tick map. This is not a separate motion simulator."""
    global CENTER
    gain,speed=4.,1.
    q,om,r=equilibrium(n,d,gain,speed,dt)
    CENTER=max(3.,r+1.)
    c,s=math.cos(om*dt),math.sin(om*dt)
    rot=np.array([[c,-s],[s,c]])
    def measured(a):
        snap=sim_for(a,n,gain,speed,dt,1).step()
        pose=next(x for x in snap.agents if x.id=="0")
        xy=np.array([pose.x-CENTER,pose.y-CENTER])@rot
        h=q[0,2]+wrap(pose.heading-om*dt-q[0,2])
        return np.array([xy[0],xy[1],h])
    residual=float(np.max(np.abs(measured(q)-q[0])))
    assert residual<1e-9
    blocks=[];eps=1e-4
    for j in (0,1):
        mat=np.zeros((3,3));phi=2*math.pi*d*j/n
        for k in range(3):
            perturb=np.zeros((n,3))
            perturb[j]=[eps*math.cos(phi),eps*math.sin(phi),0] if k==0 else [-eps*math.sin(phi),eps*math.cos(phi),0] if k==1 else [0,0,eps]
            mat[:,k]=(measured(q+perturb)-measured(q-perturb))/(2*eps)
        blocks.append(mat)
    def growth(A,B,continuous=False):
        ev=[]
        for m in range(n):
            ev.extend(np.linalg.eigvals(A+B*np.exp(2j*math.pi*m/n)))
        targets=(0j,1j*gain*math.pi*d/n,-1j*gain*math.pi*d/n) if continuous else (1+0j,np.exp(1j*om*dt),np.exp(-1j*om*dt))
        for target in targets:
            ev.pop(min(range(len(ev)),key=lambda j:abs(ev[j]-target)))
        return float(max(v.real for v in ev)) if continuous else float(math.log(max(abs(v) for v in ev))/dt)
    g=growth(*blocks)
    # Continuous-time independent analytical local blocks in agent radial frames.
    alpha=math.pi*d/n;omega=gain*alpha;radius=speed/omega
    phi=2*alpha; v=np.array([radius*(math.cos(phi)-1),radius*math.sin(phi)])
    grad=np.array([-v[1],v[0]])/(v@v)
    R=np.array([[math.cos(phi),-math.sin(phi)],[math.sin(phi),math.cos(phi)]])
    A=np.array([[0.,omega,-speed],[-omega,0.,0.],[-gain*grad[0],-gain*grad[1],-gain]])
    B=np.zeros((3,3));B[2,:2]=gain*grad@R
    cg=growth(A,B,True)
    expected=d==1 or (d==2 and n>=4) or (d==3 and n>=10) or (d==4 and n>=21) or (d==5 and n>=54)
    return dict(n=n,d=d,dt=dt,expected_stable=expected,measured_stable=g<0,match=(g<0)==expected,
                max_growth_per_s=g,continuous_growth_per_s=cg,continuous_match=(cg<0)==expected,equilibrium_residual=residual)

results=dict(version=w.__version__,wheel_sha256=sha,linear=[],trajectories=[],stability=[],table=[])
def save():
    assert sha==hashlib.sha256(wheel.read_bytes()).hexdigest()
    args.output.parent.mkdir(parents=True,exist_ok=True)
    tmp=args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(results,separators=(",",":"))+"\n",encoding="utf-8");tmp.replace(args.output)
if args.part in ("all","linear"):
    for n in (5,7,16):
        for dt in (.05,.025):
            row=linear(n,11,dt);results["linear"].append(row);save();print("linear",n,dt,row["max_discrete_error"],flush=True)
if args.part in ("all","trajectories"):
    cases=[("Fig 3",5,3.,None,seed) for seed in range(1,6)]
    cases += [("Fig 7/8 random",7,4.,None,seed) for seed in range(1,9)]
    cases += [(label,7,4.,d,seed) for label,d in (("Fig 7",1),("Fig 8",2)) for seed in (11,29)]
    for label,n,gain,d,seed in cases:
        row=trajectory(label,n,gain,.01,100 if n==5 else 180,seed,d)
        results["trajectories"].append(row);save()
        print("trajectory",label,seed,row["final_winding"],row["settled"],row["max_tail_shape_error"],flush=True)
if args.part in ("all","stability"):
    # Boundary cases in Table I, plus a separated unstable d=6 example.
    cases=((9,3),(20,4),(53,5),(54,5)) if args.fine else ((2,1),(7,1),(3,2),(4,2),(7,2),(9,3),(10,3),(20,4),(21,4),(53,5),(54,5),(55,6))
    for n,d in cases:
        for dt in ((.0001,.000025,.000005) if args.fine else (.005,.0005)):
            row=stability(n,d,dt);results["stability"].append(row);save()
            print("stability",n,d,dt,row["max_growth_per_s"],row["match"],flush=True)


if args.part=="table":
    for n in range(2,61):
        for d in range(1,min(n,9)):
            row=table_case(n,d,.000005)
            results["table"].append(row)
        save()
        print("table",n,len(results["table"]),sum(r["match"] for r in results["table"]),flush=True)
