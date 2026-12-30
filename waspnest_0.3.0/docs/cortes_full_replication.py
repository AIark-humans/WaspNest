"""Cortes et al. (2004), numerical experiments (Figs 2-6) and asynchronous cases.
The published counts, density functions, and gains are retained. The paper does
not provide its original polygon coordinates, initial poses, integrator steps, or
durations; these are explicit reconstruction choices. WaspNest alone advances
positions, headings, messages, and neighbor observations; the quadrature below
is the paper's coverage-controller/evaluator mathematics.
"""
import argparse, hashlib, json, math, sys, time
from pathlib import Path
from random import Random
import numpy as np
from numba import njit

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--wheel",type=Path,default=Path(__file__).resolve().parents[1]/"dist"/"waspnest-0.2.0.dev6-py3-none-any.whl")
p.add_argument("--output",type=Path,required=True)
p.add_argument("--figure",choices=["all","2","3","4","5","6","async1","async2"],default="all")
p.add_argument("--refine",action="store_true",help="halve the standard controller step")
p.add_argument("--seed",type=int,default=11)
p.add_argument("--quad",type=int,default=12)
p.add_argument("--reference-quad",type=int,default=22)
p.add_argument("--horizon",type=float)
a=p.parse_args();wheel=a.wheel.resolve();digest=hashlib.sha256(wheel.read_bytes()).hexdigest()
sys.path.insert(0,str(wheel))
import waspnest as w
assert str(w.__file__).startswith(str(wheel))
# Representative convex polygon in source coordinate units; origin is density center.
# Never claim these are digitized author coordinates.
DOMAIN=np.array([[-.95,-.48],[-.47,-.87],[.40,-.82],[.98,-.38],[.91,.47],[.40,.87],[-.53,.81],[-.98,.32]],dtype=float)
SHIFT=3.
def quadrature(order):
    x,y=np.polynomial.legendre.leggauss(order)
    return (x+1)/2,y/2
NODES,WEIGHTS=quadrature(a.quad)
RNODES,RWEIGHTS=quadrature(a.reference_quad)
@njit
def inside(x,y,domain):
    for i in range(len(domain)):
        ax,ay=domain[i]; bx,by=domain[(i+1)%len(domain)]
        if (bx-ax)*(y-ay)-(by-ay)*(x-ax)<-1e-10: return False
    return True
@njit
def density(x,y,mode):
    if mode==0: return math.exp(-5*(x*x+y*y))
    z=1.4*x*x+.6*y*y-.3
    if mode==1: return math.exp(-500*z*z)
    # Algebraically identical density up to multiplicative constant; normalized
    # cost and centroids are invariant. Prevent unnecessary scaling of disk mass.
    return math.exp(-500*z*(math.atan(10*z)/math.pi+.5)-500/(10*math.pi))
@njit
def clip_cell(x,y,peers,domain,radius):
    # Cell is in original coordinates. Radius restriction applied to observations.
    limit=len(peers)+len(domain)+2
    b1=np.empty((limit,2));b2=np.empty((limit,2))
    length=len(domain); b1[:length]=domain
    for j in range(len(peers)):
        px,py=peers[j]
        dx,dy=px-x,py-y
        rr=dx*dx+dy*dy
        if rr>radius*radius or rr==0.: continue
        mid=rr/2
        count=0
        sx,sy=b1[length-1]
        fs=(sx-x)*dx+(sy-y)*dy-mid
        for k in range(length):
            tx,ty=b1[k]
            ft=(tx-x)*dx+(ty-y)*dy-mid
            if (fs<=0)!=(ft<=0):
                u=fs/(fs-ft)
                b2[count,0]=sx+u*(tx-sx);b2[count,1]=sy+u*(ty-sy);count+=1
            if ft<=0:
                b2[count,0]=tx;b2[count,1]=ty;count+=1
            sx,sy,fs=tx,ty,ft
        if count==0: return b2[:0].copy()
        b1,b2=b2,b1;length=count
    return b1[:length].copy()
@njit
def moments(poly,x,y,mode,nodes,weights):
    mass=mx=my=cost=0.
    if len(poly)<3: return 0.,0.,0.,0.
    ax,ay=poly[0]
    for j in range(1,len(poly)-1):
        bx,by=poly[j];cx,cy=poly[j+1]
        ux,uy=bx-ax,by-ay;vx,vy=cx-bx,cy-by
        cross=abs(ux*vy-uy*vx)
        if cross<1e-18: continue
        for i in range(len(nodes)):
            s=nodes[i];f=weights[i]*s*cross
            for k in range(len(nodes)):
                t=nodes[k]
                qx=ax+s*(ux+t*vx);qy=ay+s*(uy+t*vy)
                vol=f*weights[k]*density(qx,qy,mode)
                ox,oy=qx-x,qy-y
                mass+=vol;mx+=vol*ox;my+=vol*oy;cost+=vol*(ox*ox+oy*oy)
    if mass<=1e-300: return mass,0.,0.,cost
    return mass,mx/mass,my/mass,cost
@njit
def adaptive_cell(x,y,peers,domain,radius):
    # Conservative version of Section IV-B's radius certificate, using clipped
    # domain instead of approximating a disk boundary. All peers received through
    # WaspNest; the policy filters observations at its current radius.
    radius=max(radius,.05)
    for _ in range(12):
        poly=clip_cell(x,y,peers,domain,radius)
        if len(poly)==0: return poly,radius
        required=0.
        for px,py in poly: required=max(required,2*math.hypot(px-x,py-y))
        if required<=radius+1e-11: return poly,max(required,.05)
        radius=required
    return clip_cell(x,y,peers,domain,1e6),radius
def wrap(x): return math.atan2(math.sin(x),math.cos(x))
def init(n,seed):
    rng=Random(seed);pts=[]
    while len(pts)<n:
        x,y=rng.uniform(-1,1),rng.uniform(-1,1)
        if inside(x,y,DOMAIN): pts.append((x,y,rng.uniform(-math.pi,math.pi)))
    return np.array(pts)
def scorer(poses,mode):
    arr=np.array([(q.x-SHIFT,q.y-SHIFT) for q in poses]); mass=cost=residual=0.
    for i,(x,y) in enumerate(arr):
        peers=np.concatenate((arr[:i],arr[i+1:]))
        poly=clip_cell(x,y,peers,DOMAIN,1e6)
        m,dx,dy,c=moments(poly,x,y,mode,RNODES,RWEIGHTS)
        mass+=m;cost+=c;residual=max(residual,math.hypot(dx,dy))
    return mass,cost,residual,arr
def run(fig,seed,refine):
    # Parameters from captions: F2 gain=1; F3 kp=6 kd=1; F4 kp=3;
    # F5/F6 kprop=1, same specified ellipse parameters.
    config={"2":(32,0,.1,200.),"3":(32,0,.05,700.),"4":(16,0,.025,250.),
            "5":(32,1,.1,500.),"6":(32,2,.1,300.),
            "async1":(12,0,.05,600.),"async2":(12,0,.05,300.)}
    n,mode,dt,horizon=config[fig]
    if refine: dt/=2
    if a.horizon is not None: horizon=a.horizon
    steps=round(horizon/dt); layout=init(n,seed)
    agents=tuple(w.AgentState(str(i),SHIFT+x,SHIFT+y,theta) for i,(x,y,theta) in enumerate(layout))
    velocity={}; updates={}; radius_readings={}; event_counts={}; tick_counts={}
    # Full neighbor measurements reproduce the paper's centralized numerical
    # examples; each policy computes its own cell. Async examples locally filter
    # to certified finite radii, with asynchronous scheduling.
    def policy(agent_id,rng):
        i=int(agent_id);vel=np.zeros(2);target=None;radius=.4
        next_update=0;last_peer_pose={};last_active={};chosen=np.zeros(2);known={}
        planned_until=0; previous_cell=None
        def act(o):
            nonlocal vel,target,radius,next_update,last_peer_pose,last_active,chosen,known,planned_until,previous_cell
            x=o.self_state.x-SHIFT;y=o.self_state.y-SHIFT
            ids=[peer.id for peer in o.neighbors]
            pp=np.array([(peer.x-SHIFT,peer.y-SHIFT) for peer in o.neighbors],dtype=float).reshape((-1,2))
            payload=None
            # Asynchronous I: transport position updates using WaspNest packets.
            # Fixed reliable broadcast channel substitutes for adaptive radio
            # hardware; radius filtering at local receiver follows IV-B.
            if fig=="async1":
                for msg in o.inbox:
                    xy=json.loads(msg.text)
                    known[msg.sender]=tuple(xy)
                if o.step==0:
                    known.update({j:tuple(v) for j,v in zip(ids,pp)})
                if o.step%3==i%3: payload=json.dumps([x,y],separators=(",",":"))
                pp=np.array(list(known.values()),dtype=float).reshape((-1,2))
            if fig.startswith("async"):
                poly,radius=adaptive_cell(x,y,pp,DOMAIN,radius)
                radius_readings[agent_id]=radius
            else: poly=clip_cell(x,y,pp,DOMAIN,1e6)
            mass,dx,dy,_=moments(poly,x,y,mode,NODES,WEIGHTS)
            update=True
            if fig=="4":
                interval=round(.5/o.dt) # paper leaves delta unspecified
                update=target is None or o.step%interval==0
                if update: target=np.array([x+dx,y+dy])
                delta=target-np.array([x,y]);dist=float(np.linalg.norm(delta))
                heading=o.self_state.heading;error=wrap(math.atan2(delta[1],delta[0])-heading) if dist>1e-12 else 0.
                if abs(error)>math.pi/2: heading+=math.pi;error=wrap(error-math.pi)
                speed=3*dist*max(0.,math.cos(error))
                cmd_heading=heading+6*error*o.dt
                velocity[agent_id]=np.array([speed*math.cos(cmd_heading),speed*math.sin(cmd_heading)])
            elif fig=="3":
                old=vel.copy();vel=old+o.dt*(6*mass*np.array([dx,dy])-old)
                speed=float(np.linalg.norm(old));cmd_heading=math.atan2(old[1],old[0])
                velocity[agent_id]=old
            elif fig.startswith("async"):
                # Separate local control cadences. Asynchronous II watches
                # moving Voronoi peers and recomputes on a new active neighbor.
                trigger=False
                if fig=="async2":
                    for j,q in zip(ids,pp):
                        prox=math.hypot(q[0]-x,q[1]-y)
                        if prox>radius+1e-10: continue
                        dd=q-np.array([x,y]); bisector=dd@dd/2
                        is_neighbor=(np.count_nonzero(np.abs((poly-[x,y])@dd-bisector)<1e-8)>=2)
                        is_active=j in last_peer_pose and math.dist(q,last_peer_pose[j])>1e-8
                        weight=3 if is_neighbor and is_active else 1 if is_neighbor else 0
                        if weight>=last_active.get(j,0)+2: trigger=True
                        last_active[j]=weight
                    last_peer_pose={j:tuple(q) for j,q in zip(ids,pp)}
                scheduled=o.step>=next_update
                update=scheduled or (fig=="async2" and trigger and o.step<planned_until)
                if update:
                    chosen=np.array([dx,dy])*(mass if fig=="async1" else 1.)
                    if fig=="async2":
                        chosen/=max(1.,float(np.linalg.norm(chosen)))
                    if scheduled:
                        next_update=o.step+rng.randint(4,8)
                        planned_until=o.step+3
                    else: event_counts[agent_id]=event_counts.get(agent_id,0)+1
                cmd=chosen if o.step<planned_until else np.zeros(2)
                speed=float(np.linalg.norm(cmd));cmd_heading=math.atan2(cmd[1],cmd[0])
                velocity[agent_id]=cmd
            else:
                speed=math.hypot(dx,dy);cmd_heading=math.atan2(dy,dx)
                velocity[agent_id]=np.array([dx,dy])
            if update: updates[agent_id]=updates.get(agent_id,0)+1
            tick_counts[agent_id]=tick_counts.get(agent_id,0)+1
            return w.Action(speed=speed,heading=cmd_heading,scan=False,broadcast=payload)
        return act
    comm=w.Network(w.Complete()) if fig=="async1" else None
    scenario=w.Scenario(w.World(6,6),agents,dt=dt,steps=steps,max_speed=20,max_turn_rate=math.pi/dt,
                        neighbor_topology=w.Complete(),communication=comm,stop_on_all_found=False)
    sim=w.Simulation(scenario,policy,seed=seed)
    trace=[]; max_cost_increase=0.;max_energy_increase=0.;outside=0;last_cost=None;last_energy=None
    sample_step=max(1,round(1/dt))
    for k in range(steps+1):
        snapshot=sim.snapshot if k==0 else sim.step()
        if k%sample_step!=0 and k!=steps: continue
        mass,cost,residual,arr=scorer(snapshot.agents,mode)
        normalized=cost/mass
        kinetic=sum(float(v@v)/2 for v in velocity.values())
        energy=3*cost+kinetic if fig=="3" else None
        if last_cost is not None:max_cost_increase=max(max_cost_increase,normalized-last_cost)
        if energy is not None and last_energy is not None:max_energy_increase=max(max_energy_increase,energy-last_energy)
        outside+=sum(not inside(x,y,DOMAIN) for x,y in arr)
        trace.append(dict(t=k*dt,cost=normalized,raw_cost=cost,mass=mass,max_centroid_residual=residual,
                          energy=energy,positions=arr.tolist()))
        last_cost=normalized;last_energy=energy
        if k%(sample_step*100)==0: print("F",fig,"t",k*dt,"J",normalized,"residual",residual,flush=True)
    final=trace[-1];points=np.array(final["positions"])
    z=1.4*points[:,0]**2+.6*points[:,1]**2-.3
    angles=np.sort(np.arctan2(math.sqrt(.6)*points[:,1],math.sqrt(1.4)*points[:,0])%(2*math.pi))
    gaps=np.diff(np.r_[angles,angles[0]+2*math.pi])
    return dict(figure=fig,n=n,seed=seed,dt=dt,horizon=horizon,domain=DOMAIN.tolist(),initial=layout.tolist(),
                initial_cost=trace[0]["cost"],final_cost=final["cost"],cost_reduction_pct=100*(1-final["cost"]/trace[0]["cost"]),
                final_centroid_residual=final["max_centroid_residual"],max_sampled_cost_increase=max_cost_increase,
                max_sampled_energy_increase=max_energy_increase,initial_energy=trace[0]["energy"],final_energy=final["energy"],
                outside_pose_samples=int(outside),ellipse_mean_abs_implicit_error=float(np.mean(np.abs(z))),
                ellipse_max_angular_gap_rad=float(max(gaps)),fraction_inside_ellipse=float(np.mean(z<=0)),
                policy_updates=sum(updates.values()),monitoring_events=sum(event_counts.values()),final_mean_sensing_radius=(sum(radius_readings.values())/len(radius_readings) if radius_readings else None),
                trace=trace)
out=dict(version=w.__version__,wheel_sha256=digest,seed=a.seed,refine=a.refine,quadrature=a.quad,reference_quadrature=a.reference_quad,results=[])
for f in (["2","3","4","5","6","async1","async2"] if a.figure=="all" else [a.figure]):
    t=time.perf_counter()
    row=run(f,a.seed,a.refine);out["results"].append(row);row["wall_s"]=time.perf_counter()-t
    assert hashlib.sha256(wheel.read_bytes()).hexdigest()==digest
    a.output.parent.mkdir(parents=True,exist_ok=True)
    temp=a.output.with_suffix(".tmp")
    temp.write_text(json.dumps(out,separators=(",",":"))+"\n",encoding="utf-8");temp.replace(a.output)
    print("DONE",f,row["cost_reduction_pct"],row["final_centroid_residual"],row["wall_s"],flush=True)

