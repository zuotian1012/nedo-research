"""Replot existing 50 ms CPU trajectories. No solver imports or measurements."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import platform
from pathlib import Path
from statistics import median

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

LAB = Path(__file__).resolve().parents[2]
OUT = LAB.parent / "build" / "orderplot01"
CASES = [("ordertrack01", 64, 120), ("ordertrack01", 128, 120), ("ordertrack02", 64, 300)]
LABELS = {
    "PCG": "PCG", "C_PCG": "C + PCG", "PCG4": "PCG  (strict)",
    "C_PCG4": "C + PCG  (strict)", "NewtonCG": "Newton–CG",
    "S20": "Net ×20", "S_C0": "C → Net ×20",
    "S_C5": "Net ×5 → C → ×15", "S_C5_carry": "Net ×5 → C → ×15   carry",
    "S_C20": "Net ×20 → C",
}
HASHES = {}


def read(p):
    HASHES[p.relative_to(LAB).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return p.read_text(encoding="utf-8")


def write_csv(name, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def analyze():
    records, derived = [], []
    for source, n, hz in CASES:
        folder = LAB / "results" / source
        meta = json.loads(read(folder / "manifest.json"))
        assert meta["physical_s"] == .05 and meta["rel"] == .01 and meta["pos_m"] == 1e-6
        assert meta["repeats"] == 3 and meta["warmup"] == 1
        assert not json.loads(read(folder / "errors.json"))
        # Match both archived runs to the same solver revision.
        assert meta["sha256"]["research/scripts/order_track.py"] == "c1c20887eed89dda02b3c0f0359744e908f88651b8f21d8050a40fc397a18e4c"
        def table(name):
            return [r for r in csv.DictReader(read(folder / (name+".csv")).splitlines())
                    if int(r["n"]) == n and int(r["hz"]) == hz]
        runs, steps, summary, ref = [table(k) for k in ("runs", "steps", "summary", "reference")]
        K = hz // 20
        assert len(ref) == K and max(float(z["rel"]) for z in ref) <= 5e-10
        assert len(runs) == len(meta["arms"])*4 and len(steps) == K*len(runs)
        for arm in meta["arms"]:
            key = dict(source=source, n=n, hz=hz, arm=arm)
            agg, = [r for r in summary if r["arm"] == arm]
            times = []
            for rep in range(1, 4):
                def match(t):
                    return t["arm"] == arm and int(t["repeat"]) == rep
                z, = [r for r in runs if match(r)]
                s = [r for r in steps if match(r)]
                assert [int(t["step"]) for t in s] == list(range(1, K+1))
                assert float(z["duration_ms"]) == 50 and int(z["steps"]) == K
                time = float(z["setup_ms"]) + float(z["init_ms"]) + sum(float(t["step_ms"]) for t in s)
                assert math.isclose(time, float(z["total_ms"]))
                times.append(float(z["total_ms"]))
                nums = [{k: float(t[k]) for k in ("pre_rel", "pre_um", "rel", "um", "v_rms_m_s", "extra_newton")}
                        for t in s]
                if rep == 1:
                    first = nums
                else:
                    assert first == nums, "Timing repetitions disagree on step diagnostics"
                assert all(t["rel"] <= .01 for t in nums)
            assert median(times) == float(agg["total_ms"])
            Eprev, D, rows = 0., 0., []
            for i, t in enumerate(first, 1):
                E = t["um"]
                hV = 1e6*t["v_rms_m_s"]/hz
                assert abs(E-Eprev)-1e-8 <= hV <= E+Eprev+1e-8
                rows.append(dict(**key, step=i, predictor_rms_um=D,
                                 pre_rel=t["pre_rel"], pre_um=t["pre_um"], extra_newton=int(t["extra_newton"]),
                                 rel=t["rel"], um=E, velocity_error_rms_m_s=t["v_rms_m_s"],
                                 pre_pass=int(t["pre_rel"] <= .01 and t["pre_um"] <= 1),
                                 post_pass=int(t["rel"] <= .01 and E <= 1)))
                # e = x - x_ref. Next target mismatch is 2 e_k - e_(k-1).
                D = math.sqrt(2*E**2 - Eprev**2 + 2*hV**2)
                if i == 1:
                    assert math.isclose(D, 2*E, rel_tol=1e-6, abs_tol=1e-9)
                Eprev = E
            derived.extend(rows)
            counts = dict(pre_hit_steps=sum(t["pre_pass"] for t in rows),
                          hit_steps=sum(t["post_pass"] for t in rows),
                          recovery_steps=sum(t["extra_newton"] > 0 for t in rows),
                          peak_um=max(t["um"] for t in rows))
            assert all(float(agg[k]) == v for k,v in counts.items())
            records.append(dict(**key, steps=K, **counts, peak_rel=max(t["rel"] for t in rows),
                                rep1_ms=times[0], rep2_ms=times[1], rep3_ms=times[2],
                                total_ms=median(times), min_ms=min(times), max_ms=max(times)))
    assert len(derived) == 195 and len(records) == 25
    nets = [t for t in derived if t["arm"].startswith("S")]
    assert len(nets) == 60 and all(t["extra_newton"] > 0 and t["pre_rel"] > .01 for t in nets)
    write_csv("by_step.csv", derived)
    write_csv("by_method.csv", records)
    return records


def plot(records):
    mpl.rcParams.update({"font.family":"DejaVu Sans","svg.fonttype":"path",
                        "svg.hashsalt":"orderplot01","text.hinting":"none"})
    W, H = 1420, 1170
    fig = Figure(figsize=(W/72,H/72),dpi=72)
    FigureCanvasAgg(fig)
    ax = fig.add_axes((0,0,1,1),xlim=(0,W),ylim=(H,0))
    ax.set_axis_off()
    dark, muted, rule = "#152C43", "#4E6577", "#DCE4E9"
    coarse, net, fail = "#00766D", "#6956A1", "#B33B22"
    def text(x,y,s,size=15,c=dark,bold=False,at="left"):
        ax.text(x,y,s,ha=at,va="center",fontsize=size,color=c,
                fontweight="bold" if bold else "normal",zorder=5)
    def box(x,y,w,h,c):
        ax.add_patch(Rectangle((x,y),w,h,lw=0,fc=c,zorder=0))
    def line(a,b,y,c=rule,lw=1):
        ax.plot([a,b],[y,y],color=c,lw=lw,solid_capstyle="butt",zorder=2)
    def vertical(x,y,z,c=rule,lw=1,ls="-"):
        ax.plot([x,x],[y,z],color=c,lw=lw,ls=ls,zorder=2)
    def dot(x,y,c,shape="o",size=7):
        ax.plot([x],[y],marker=shape,color=c,ms=size,mew=1.8 if shape=="x" else 0,zorder=4)
    def tx(v): return 276+365*math.log(v/60,30000/60)
    def ex(v): return 768+314*math.log(v/4e-5,5/4e-5)
    text(30,36,"Cost and position error over 50 ms of cloth motion",28,dark,True)
    text(30,74,"Among methods that passed every step, Newton–CG had the lowest median time at 120 Hz and coarse + PCG at 300 Hz.",17)
    line(30,W-30,101,dark,1.5)
    text(34,128,"Method",16,dark,True)
    text(276,128,"Total CPU time  (ms)",16,dark,True)
    text(740,128,"Median",14,muted,False,"right")
    text(768,128,"Peak position RMS  (µm)",16,dark,True)
    text(1165,128,"Peak",14,muted,False,"right")
    text(1240,123,"Steps passed",14,dark,True,"center")
    text(1240,146,"pre → final",13,muted,False,"center")
    text(1350,123,"Refined¹",14,dark,True,"center")
    text(1350,146,"steps",13,muted,False,"center")
    for x,s in [(100,"100"),(300,"300"),(1000,"1k"),(3000,"3k"),(10000,"10k"),(30000,"30k")]:
        text(tx(x),154,s,12,muted,False,"center")
    for x,s in [(1e-4,"10⁻⁴"),(1e-3,"10⁻³"),(.01,"0.01"),(.1,"0.1"),(1,"1 µm")]:
        text(ex(x),154,s,12,fail if x==1 else muted,x==1,"center")
    y, dh = 172, 30.5
    for source,n,hz in CASES:
        group = [r for r in records if r["n"]==n and r["hz"]==hz]
        best = min(r["total_ms"] for r in group if r["hit_steps"] == r["steps"])
        box(30,y,W-60,30,"#EAF0F4")
        text(38,y+15,f"{n}²  ·  {hz} Hz  ·  {hz//20} steps",15,dark,True)
        text(1381,y+15,"No network variants tested" if hz==300 else "Five classical and five capped network variants",13,muted,False,"right")
        y+=30
        end = y+dh*len(group)
        box(ex(1),y,ex(5)-ex(1),end-y,"#FFF0EA")
        for v in (100,300,1000,3000,10000,30000):
            vertical(tx(v),y,end)
        for v in (1e-4,.001,.01,.1):
            vertical(ex(v),y,end)
        vertical(ex(1),y,end,fail,1.3,"--")
        for r in group:
            arm = r["arm"]
            clr = net if arm.startswith("S") else coarse if arm.startswith("C_") else dark
            yc = y+dh/2
            if arm=="S20": line(30,W-30,y)
            text(38,yc,LABELS[arm],15,clr,arm in ("NewtonCG","C_PCG"))
            lo,mid,hi = [tx(r[k]) for k in ("min_ms","total_ms","max_ms")]
            line(lo,hi,yc,clr,1.6)
            for xx in (lo,hi): vertical(xx,yc-4.5,yc+4.5,clr,1.2)
            dot(mid,yc,clr,"o",8)
            text(740,yc,f'{r["total_ms"]:,.1f}',15,clr,r["total_ms"]==best,"right")
            e = r["peak_um"]
            ec = coarse if e<=1 else fail
            line(ex(e),ex(1),yc,("#94C9BF" if e<=1 else "#E6A38F"),2)
            dot(ex(e),yc,ec,"o" if e<=1 else "x",8)
            es = f"{e:.3f}" if e>=.01 else f"{e:.1e}".replace("e-0","e−")
            text(1165,yc,es,14,ec,e>1,"right")
            text(1222,yc,str(r["pre_hit_steps"]),15,muted,False,"right")
            text(1240,yc,"→",15,muted,False,"center")
            text(1258,yc,str(r["hit_steps"]),15,ec,True)
            text(1350,yc,str(r["recovery_steps"]),15,muted,False,"center")
            y+=dh
        y+=9
    line(30,W-30,y,dark,1.4)
    text(30,y+22,"Time includes setup and all updates. Dots and whiskers show the median and range of three timing repeats on a shared CPU. Both axes use log scales.",14)
    text(30,y+45,"Each step requires relative residual ≤ 1% and mass-weighted position RMS ≤ 1 µm. Crosses mark trajectories exceeding the limit after any refinement.",14)
    text(30,y+68,"C = one 9² coarse correction. Net = frozen optimizer capped at 0.2 mm per axis. Strict = 10⁻⁴ solver tolerance. Carry retains scale across C.",14)
    text(30,y+91,"¹ Steps requiring extra Newton–CG updates. All 60 capped network candidates needed them. Step counts refer to one trajectory per configuration.",14)
    assert y+105 < H
    fig.savefig(OUT/"figure.svg",metadata={"Date":None})
    fig.savefig(OUT/"figure.png",dpi=104)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True, parents=True)
    read(Path(__file__).resolve())
    plot(analyze())
    (OUT/"manifest.json").write_text(json.dumps(dict(python=platform.python_version(),
        matplotlib=mpl.__version__,sha256_relative_to_research=HASHES),indent=2)+"\n",encoding="utf-8")
