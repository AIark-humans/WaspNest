"""Render replication figures from recorded WaspNest trajectories (no simulation)."""
import argparse,json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p=argparse.ArgumentParser()
p.add_argument("--build",type=Path,default=Path(__file__).resolve().parents[1]/"build")
args=p.parse_args();B=args.build;O=B/"full-replication-figures";O.mkdir(exist_ok=True)
def clip(poly,point,peer):
    out=[];a=poly[-1];d=peer-point;b=(peer+point)@d/2
    fa=a@d-b
    for c in poly:
        fc=c@d-b
        if (fa<=0)!=(fc<=0):out.append(a+(fa/(fa-fc))*(c-a))
        if fc<=0:out.append(c)
        a,fa=c,fc
    return np.array(out)
def draw_cell(ax,positions,domain):
    for i,point in enumerate(positions):
        poly=domain.copy()
        for j,peer in enumerate(positions):
            if i!=j and len(poly):poly=clip(poly,point,peer)
        if len(poly):ax.plot(*np.vstack([poly,poly[0]]).T,color="#506070",lw=.65)
    ax.scatter(*positions.T,s=11,c="#d83b33",zorder=4)
def setup(ax,domain):
    ax.plot(*np.vstack([domain,domain[0]]).T,c="#242d38",lw=1.3)
    ax.set_aspect("equal");ax.set_xlim(-1.05,1.05);ax.set_ylim(-1.05,1.05)
    ax.set_xlabel("x");ax.set_ylabel("y");ax.grid(alpha=.12)
def overlay_density(ax,fig):
    theta=np.linspace(0,2*np.pi,300)
    if fig in ("5","6"):ax.plot(np.sqrt(.3/1.4)*np.cos(theta),np.sqrt(.3/.6)*np.sin(theta),"--",c="#2c8271",lw=1.2,label="Target ellipse")
    else:ax.scatter([0],[0],s=13,c="#2c8271",marker="x",zorder=5)
coverage=B/"cortes-full-results.json"
if coverage.exists():
    cov_rows=json.loads(coverage.read_text())["results"]
    refined=B/"cortes-ellipse-refined.json"
    if refined.exists():
        cov_rows=[json.loads(refined.read_text())["results"][0] if r["figure"]=="5" else r for r in cov_rows]
    for row in cov_rows:
        if row["figure"] not in ("2","3","4","5","6"):continue
        tr=row["trace"];dom=np.array(row["domain"]);pts=np.array([v["positions"] for v in tr]);fig=row["figure"]
        f,axs=plt.subplots(1,3,figsize=(11,4),layout="constrained")
        for ax in axs:setup(ax,dom);overlay_density(ax,fig)
        draw_cell(axs[0],pts[0],dom);axs[0].set_title("Initial configuration")
        for j in range(row["n"]):axs[1].plot(*pts[:,j,:].T,lw=.8)
        axs[1].set_title("WaspNest trajectories")
        draw_cell(axs[2],pts[-1],dom);axs[2].set_title("Final configuration")
        f.suptitle(f"Cortes et al. (2004), Fig. {fig} reconstruction — {row['n']} agents")
        f.savefig(O/f"cortes-fig{fig}.png",dpi=180);plt.close(f)
    f,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for row in cov_rows:
        tr=row["trace"];ax.plot([x["t"] for x in tr],[x["cost"]/tr[0]["cost"] for x in tr],label="Fig "+row["figure"])
    ax.set_xlabel("Time (s)");ax.set_ylabel("Coverage cost / initial cost");ax.legend(ncol=2);ax.grid(alpha=.2)
    f.savefig(O/"cortes-cost.png",dpi=180);plt.close(f)
marshall=B/"marshall-full-results.json"
if marshall.exists():
    rs=json.loads(marshall.read_text())
    for lab,winding,file in (("Fig 3",1,"marshall-fig3.png"),("Fig 7/8 random",1,"marshall-fig7.png"),("Fig 7/8 random",2,"marshall-fig8.png")):
        row=next((r for r in rs["trajectories"] if r["figure"]==lab and r["settled"] and r["final_winding"]==winding),None)
        if not row:continue
        p0=np.array(row["trace"][0][1]);trace=np.array([x[1] for x in row["trace"]]);end=trace[-1]
        f,axs=plt.subplots(1,3,figsize=(11,4),layout="constrained")
        for ax in axs:ax.set_aspect("equal");ax.grid(alpha=.15);ax.set_xlabel("x (m)");ax.set_ylabel("y (m)")
        for j in range(row["n"]):
            axs[0].scatter(*p0[j,:2]);axs[0].text(*p0[j,:2],str(j+1))
            axs[0].quiver(*p0[j,:2],np.cos(p0[j,2]),np.sin(p0[j,2]),angles="xy",scale_units="xy",scale=6)
            axs[1].plot(*trace[:,j,:2].T,lw=.8)
        axs[0].set_title("Seeded initial conditions");axs[1].set_title("WaspNest trajectories")
        axs[2].plot(*np.vstack([end[:,:2],end[0,:2]]).T,"o-",lw=1.2)
        for j in range(row["n"]):axs[2].text(*end[j,:2],str(j+1))
        axs[2].set_title(f"Final polygon {{{row['n']}/{winding}}}")
        f.suptitle(f"Marshall et al. (2004) — {file[9:-4]} reconstruction (seed {row['seed']})")
        f.savefig(O/file,dpi=180);plt.close(f)
table=B/"marshall-stability-table.json"
if table.exists():
    from matplotlib.colors import ListedColormap
    rows=json.loads(table.read_text())["table"]
    grid=np.full((8,59),np.nan)
    for r in rows: grid[r["d"]-1,r["n"]-2]=int(r["measured_stable"])
    cmap=ListedColormap(["#d95f57","#388a76"])
    cmap.set_bad("#e1e1e1")
    f,ax=plt.subplots(figsize=(12,3.8),layout="constrained")
    ax.imshow(grid,origin="lower",aspect="auto",extent=[1.5,60.5,.5,8.5],cmap=cmap,vmin=0,vmax=1,interpolation="nearest")
    ax.set_xlabel("Number of vehicles n");ax.set_ylabel("Polygon winding d");ax.set_yticks(range(1,9))
    ax.set_title(f"Local stability from WaspNest steps: {sum(r['match'] for r in rows)}/{len(rows)} match paper classifications")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color="#388a76",label="Stable"),Patch(color="#d95f57",label="Unstable"),Patch(color="#e1e1e1",label="Not defined")],loc="upper left",ncol=3)
    f.savefig(O/"marshall-stability-table.png",dpi=180);plt.close(f)
print(O)

