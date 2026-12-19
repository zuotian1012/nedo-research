"""Offline cross-checks for resk01. No simulator or GPU imports."""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

SIZES = (51, 75, 101, 151)
STEPS = (43, 70, 92, 120)
BUDGET = (15, 30, 60, 120)
REPS = (1, 2, 3)
GEOMETRY = ["inside", "same", "other", "body_active", "body_excluded", "uncertain"]


def check_table(path, **axes):
    df = pd.read_csv(path)
    keys = list(df[list(axes)].itertuples(index=False, name=None))
    assert sorted(keys) == sorted(itertools.product(*axes.values())), path
    assert np.isfinite(df.select_dtypes("number")).all().all(), path
    return df


def check_run(src, probe, dest):
    regression = pd.read_csv(probe/"pairs.csv")
    assert len(regression) == 10 and regression.frame.nunique() == 10
    assert regression[["same_vt", "same_ee", "same_refresh"]].all().all()
    assert (regression.delta_m == 0).all()
    signatures = []
    rows, first, stages, benchmarks = [], [], [], []
    for n in SIZES:
        path = src/f"n{n}"
        meta = json.loads((path/"meta.json").read_text())
        done = json.loads((path/"done.json").read_text())
        assert not (path/"error.txt").exists()
        assert meta["git"] == "8124a20d8c7964363c15894e8ec17691702f2ab3"
        assert meta["n"] == done["n"] == n == meta["plan"]["scene"].pop("resolution")
        assert meta["vertices"] == 5*n*n and meta["faces"] == 10*(n-1)**2
        assert meta["law"] == "native"
        signature = {k: meta[k] for k in ("plan", "cfg", "sha256", "seed", "gpu", "torch", "warp", "cuda", "git")}
        if signatures:
            assert signature == signatures[0]
        # Compare original run fingerprints across grids. Solver files stay upstream.
        assert meta["sha256"]["checkpoints/2026-12-05.pt"] == "2be06733c735120e89ad008b1a79e216290a3026db9b83d5cb6389e06b3c498f"
        signatures.append(signature)
        start = check_table(path/"start.csv", step=STEPS, rep=REPS)
        assert not start.isna().any().any()
        for col in ("state_sha256", "prepared_sha256", "cached"):
            assert start.groupby("step")[col].nunique().eq(1).all()
        p = check_table(path/"parent.csv", step=range(1, 121))
        t = check_table(path/"trace.csv", n=[n], step=STEPS, rep=REPS, k=range(121))
        m = check_table(path/"metrics.csv", n=[n], step=STEPS, rep=REPS, k=(0, *BUDGET))
        w = check_table(path/"warmup.csv", n=[n], step=STEPS, rep=[0], k=BUDGET)
        z = check_table(path/"timing.csv", n=[n], step=STEPS, rep=REPS, k=BUDGET)
        assert z.warmup.eq(0).all() and w.warmup.eq(1).all() and min(z.ms.min(), w.ms.min()) > 0
        assert (done["trace"], done["metrics"], done["time_with_warmup"]) == (len(t), len(m), len(z)+len(w))
        idx = ["step", "rep", "k"]
        cols = ["grad_N", "rms_mN", "rel"]
        np.testing.assert_allclose(m.set_index(idx)[cols].sort_index(),
            t.loc[t.k.isin(m.k)].set_index(idx)[cols].sort_index())
        np.testing.assert_allclose(t.rms_mN, 1e3*t.grad_N/np.sqrt(5*n*n), rtol=1e-9)
        np.testing.assert_allclose(t.rel, t.grad_N/t.groupby(["step","rep"]).grad_N.transform("first"),
                                   rtol=1e-9)
        np.testing.assert_allclose(m.spectrum_N, m.grad_N, rtol=1e-9)
        np.testing.assert_allclose(m.high_common_frac+m.high_tail_frac, m.high_frac, rtol=1e-9)
        np.testing.assert_allclose(m.dc_frac+m.low_frac+m.mid_frac+m.high_frac, 1., rtol=1e-9)
        assert m.checked.eq(1).all()
        f = pd.read_csv(path/"force_check.csv")
        active = f.loc[f.mm > 0]
        assert len(active) == 18 and np.isfinite(active[["load_N","finite_difference_N"]]).all().all()
        rows.append(dict(n=n, mass_kg=meta["mass_kg"], parent_steps=len(p),
            first_ball_lt2mm=p.loc[p.ball_mm<2,"step"].min(), first_floor_lt2mm=p.loc[p.floor_mm<2,"step"].min(),
            parent_ball_min_mm=p.ball_mm.min(), parent_floor_min_mm=p.floor_mm.min(),
            torch_peak_MiB=done["peak_MiB"], diagnostic_rows=len(t), timed_steps=len(z), warmups=len(w),
            checked=int(m.checked.sum()), **{col:int(m[col].sum()) for col in GEOMETRY},
            minimum_mesh_ball_mm=m.mesh_ball_mm.min(), minimum_mesh_floor_mm=m.mesh_floor_mm.min(),
            minimum_frozen_mm=m.plane_min_mm.min(), max_stretch=m.stretch_max.max(),
            fd_err_N=(active.load_N-active.finite_difference_N).abs().max(),
            max_load_err_N=m.force_check_N.max(), max_norm_diff_N=m.summed_diff_N.max(),
            max_relative_norm_diff=(m.summed_diff_N/m.grad_N).max(), max_parseval=m.parseval_rel.max()))
        for (step, rep), trace in t.groupby(["step", "rep"]):
            y = trace.sort_values("k").set_index("k").rel
            hit = y.index[y <= .01]
            last_above = y.index[y > .01].max()
            first.append(dict(n=n, step=step, rep=rep, first_le_1pct=hit.min() if len(hit) else None,
                stays_le_1pct_to_120=last_above+1 if last_above<120 else None,
                min_rel=y.min(), k_min=y.idxmin(), max_rel=y.max(), k_max=y.idxmax(),
                **{f"rel_{k}":y.loc[k] for k in BUDGET}))
        for (step, k), v in m.groupby(["step", "k"]):
            q = z.loc[(z.step == step) & (z.k == k)]
            a = p[p.step == step].iloc[0]
            stages.append(dict(n=n, step=step, k=k, passed=int((v.rel<=.01).sum()),
                rel_min=v.rel.min(), rel_median=v.rel.median(), rel_max=v.rel.max(),
                rms_mN=v.rms_mN.median(), long_frac=(v.dc_frac+v.low_frac).median(),
                high_frac=v.high_frac.median(), high_tail_frac=v.high_tail_frac.median(),
                log_scale=t.loc[(t.step==step) & (t.k==k)].log_scale.median(),
                ball_y_N=v.ball_y_N.median(), floor_y_N=v.floor_y_N.median(),
                candidate_pairs_parent=int(a.vt+a.ee), ms_min=q.ms.min(), ms=q.ms.median(), ms_max=q.ms.max()))
        for k in BUDGET:
            worst = m[m.k==k].groupby("step")[["rel","rms_mN"]].max()
            benchmarks.append(dict(n=n, k=k, states=len(worst),
                all_le_10pct=int(worst.rel.le(.10).sum()), all_le_1pct=int(worst.rel.le(.01).sum()),
                all_le_01pct=int(worst.rel.le(.001).sum()), all_rms_le_1mN=int(worst.rms_mN.le(1.).sum())))
    dest.mkdir(exist_ok=True, parents=True)
    summary, hits, grid = map(pd.DataFrame, [rows, first, stages])
    summary.to_csv(dest/"checks.csv", index=False)
    hits.to_csv(dest/"threshold.csv", index=False)
    grid.to_csv(dest/"stages.csv", index=False)
    sensitivity = pd.DataFrame(benchmarks)
    sensitivity.to_csv(dest/"sensitivity.csv", index=False)
    print(sensitivity.drop(columns="n").groupby("k").sum())
    sustained = hits.groupby(["n","step"]).stays_le_1pct_to_120
    stable = pd.concat([sustained.count().rename("repeats_stable"),
                        sustained.max().where(sustained.count()==3).rename("k_all_stable_to_120")], axis=1)
    stable.to_csv(dest/"sustained.csv")
    print(stable.k_all_stable_to_120.unstack())
    print(summary.to_string(index=False))
    print("Cells at <=1% (>=2/3 and 3/3), total individual passes, out of 16,16,48")
    for k in BUDGET:
        passed = grid.loc[grid.k==k,"passed"]
        print(k, (passed>=2).sum(), (passed==3).sum(), passed.sum())
    print("Endpoint flags including excluded bodies", int(summary[GEOMETRY].sum().sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("src", "probe", "dest"):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    check_run(args.src, args.probe, args.dest)
