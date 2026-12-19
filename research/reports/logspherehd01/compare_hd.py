"""Report all repetitions, common horizons and survivor-only summaries separately."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
SRC=Path(sys.argv[1])
REPEAT=Path(sys.argv[2])
OUT=Path(sys.argv[3]) if len(sys.argv)>3 else HERE
OUT.mkdir(exist_ok=True,parents=True)
arms=("native","log")


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def measures(df):
    return dict(samples=len(df),initial_N=df.initial_N.median(),r_N=df.grad_N.median(),
        rms_mN=df.grad_N.median()*1000/np.sqrt(df.vertices.iloc[0]),
        r95_N=df.grad_N.quantile(.95),rel_pct=df.rel.median()*100,passed=int((df.rel<=.01).sum()),
        min_ball_vertex_mm=df.mesh_ball_mm.min(),min_floor_vertex_mm=df.mesh_floor_mm.min(),
        max_stretch=df.stretch_max.max(),max_ball_y_N=df.ball_y_N.abs().max(),
        max_floor_y_N=df.floor_y_N.abs().max(),max_check_N=df.force_diff_N.max())


trialrows=[]
allsteps=[]
checks={}
fixed=None
for res,series,d in [(51,1,SRC/"low"),(101,1,SRC),(101,2,REPEAT)]:
    for arm in arms:
        base=d/arm
        meta=read(base/"meta.json")
        assert meta["plan"]["scene"].pop("resolution")==res
        assert meta["git"].startswith("8124a20") and meta["external_dat"]
        assert meta["vertices"]==5*res**2 and meta["faces"]==10*(res-1)**2
        sig={k:meta[k] for k in ("git","config","plan","execution","gpu","torch","warp","sha256")}
        if fixed is None:
            fixed=sig
            # This release ships measurements and fingerprints, without simulator files.
            assert sig["sha256"]["checkpoints/2026-12-05.pt"] == "2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f"
        assert fixed==sig
        assert checks.setdefault(res,meta["input_hash"])==meta["input_hash"]
        loads=pd.read_csv(base/"check.csv")
        positive=loads[loads.mm>0]
        assert len(positive)==18 and np.allclose(positive.load_N,positive.finite_difference_N,rtol=2.e-5,atol=1.e-8)
        assert (np.isinf(loads.energy_J[loads.mm<=0])==(arm=="log")).all()
        trials=read(base/"runs.json")
        assert len(trials)==4 and trials[0]["trial"]==0
        for r in trials[1:]:
            t=r["trial"]
            df=pd.read_csv(base/f"steps_{t}.csv")
            geo=pd.read_csv(base/f"geometry_{t}.csv")
            assert len(df)==r["completed"]==len(geo)-1 and geo.checked.all()
            assert abs(df.ms.sum()/1000-r["seconds"])<1e-6
            assert (df.step.values==np.arange(1,len(df)+1)).all()
            assert np.allclose(df.rel,df.grad_N/df.initial_N)
            df["vertices"]=meta["vertices"]
            df["law"]=arm
            df["res"]=res
            df["rep"]=(series-1)*3+t
            df["full"]=len(df)==150
            allsteps.append(df)
            trialrows.append(dict(res=res,law=arm,series=series,trial=t,completed=len(df),
                failure=r["failure"],first_ball=df.loc[df.ball_mm<2,"step"].min(),
                first_floor=df.loc[df.floor_mm<2,"step"].min(),first_cloth=df.loc[df.cloth_J>0,"step"].min(),
                full_ms=df.ms.sum() if len(df)==150 else None,
                hit_steps=(geo[["same","other","body_active"]].sum(axis=1)>0).sum(),
                uncertain_steps=(geo.uncertain>0).sum(),negative_vertices=df.inside.sum(),
                peak_allocated_MiB=r["peak_MiB"],**measures(df)))
assert checks[51]["body"]==checks[101]["body"]
df=pd.concat(allsteps)
runs=pd.DataFrame(trialrows)
runs.to_csv(OUT/"trials.csv",index=False)
start=int(runs.first_ball.max())
end=int(runs.completed.min())
assert start<=end
rows=[]
for name,l,h,subset in [("common",start,end,False),("prefix",1,end,False),
                         ("full",1,150,True),("contact",start,150,True),
                         ("drape",51,90,True),("floor",91,100,True),("late",101,150,True)]:
    for (res,law),batch in df.groupby(["res","law"]):
        s=batch[batch.step.between(l,h)&(batch.full if subset else True)]
        if not len(s):
            continue
        times=s.groupby("rep").ms.mean()
        assert len(s)==len(times)*(h-l+1)
        rows.append(dict(region=name,full_only=subset,start=l,end=h,res=res,law=law,reps=len(times),
                    ms=times.median(),min_ms=times.min(),max_ms=times.max(),**measures(s)))
summary=pd.DataFrame(rows)
summary.to_csv(OUT/"summary.csv",index=False)
print(runs[["res","law","series","trial","completed","first_ball","first_floor",
            "hit_steps","uncertain_steps","negative_vertices","max_check_N"]].to_string(index=False))
print(summary[["region","res","law","reps","samples","ms","r_N","rms_mN","rel_pct","passed"]].round(4).to_string(index=False))
