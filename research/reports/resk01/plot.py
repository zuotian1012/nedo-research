"""CPU-only figures and tables for the fixed-state sweep.

Run with .venv's Python: python -B research/reports/resk01/plot.py SRC DEST.
Numbers in detail.csv are medians over positive repeat IDs for *one*
resolution, physical step and K. The associated *_min and *_max values are
the full range, not confidence bounds. Timing comes only from timing.csv.
summary.csv keeps physical steps separate even within a resolution/K cell.
"""
import argparse
from pathlib import Path
import os

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np
import pandas as pd

SIZES = (51, 75, 101, 151)
STEPS = (43, 70, 92, 120)
KS = (0, 15, 30, 60, 120)
GROUP = ["n", "step", "k"]
EXPECTED = 3
TRACE = ["grad_N", "rel", "rms_mN"]
BANDS = ["dc", "low", "mid", "high"]
INK, MUTED, GRID = "#122F45", "#4B6274", "#DDE6EC"
COLORS = ("#1965AA", "#00937E", "#C85116", "#784EB2")
MARKERS = ("o", "s", "D", "^")


def read(src, filename, fields, ks):
    """Keep all available cells. Never substitute zeros or infer unmeasured K."""
    chunks = []
    for n in SIZES:
        path = src/f"n{n}"/filename
        if not path.exists():
            print(f"Missing {path}")
            continue
        try:
            table = pd.read_csv(path)
        except pd.errors.EmptyDataError:
            print(f"Empty {path}")
            continue
        if table.empty:
            continue
        table = table[["step", "k", "rep", *fields]].apply(pd.to_numeric)
        table = table.loc[table.rep.gt(0) & table.step.isin(STEPS) & table.k.isin(ks)].copy()
        if table.duplicated(["step", "k", "rep"]).any():
            raise ValueError(f"Duplicate trial in {path}")
        bad = ~np.isfinite(table[[c for c in fields if c != "rel"]]).all(axis=1)
        if bad.any():
            print(f"{path} has {bad.sum()} nonfinite rows, excluded from valid counts")
        table = table.loc[~bad].copy()
        table.replace([np.inf, -np.inf], np.nan, inplace=True)
        if (table[fields] < 0).any().any():
            raise ValueError(f"Negative norms, ratios or timing in {path}")
        if "rms_mN" in fields:
            np.testing.assert_allclose(table.rms_mN, table.grad_N * 1000/np.sqrt(5*n*n),
                                       rtol=1e-4, atol=1e-8)
        chunks.append(table.assign(n=n))
    if not chunks:
        return pd.DataFrame(columns=GROUP+["rep", *fields], dtype=float)
    return pd.concat(chunks, ignore_index=True)


def reduce_repeats(df, fields, count):
    group = df.groupby(GROUP)
    center = group[fields].median()
    lo = group[fields].min().add_suffix("_min")
    hi = group[fields].max().add_suffix("_max")
    return pd.concat([group.size().rename(count), center, lo, hi], axis=1)


def collect(src, trace=None):
    if trace is None:
        trace = read(src, "trace.csv", TRACE, range(KS[-1]+1))
    metrics = read(src, "metrics.csv", [b+s for b in BANDS for s in ("_N", "_frac")], KS)
    timing = read(src, "timing.csv", ["ms"], KS[1:])
    # Orthogonality applies within one sample, before computing any median.
    metrics["long_N"] = np.hypot(metrics.dc_N, metrics.low_N)
    metrics["long_frac"] = metrics.dc_frac + metrics.low_frac
    index = pd.MultiIndex.from_product([SIZES, STEPS, range(KS[-1]+1)], names=GROUP)
    curves = reduce_repeats(trace, TRACE, "trace_reps").reindex(index)
    curves["trace_reps"] = curves.trace_reps.fillna(0).astype(int)
    detail = curves.loc[curves.index.get_level_values("k").isin(KS)].copy()
    bands = [b+s for b in BANDS+["long"] for s in ("_N", "_frac")]
    detail = detail.join(reduce_repeats(metrics, bands, "spectrum_reps"))
    detail = detail.join(reduce_repeats(timing, ["ms"], "timing_reps"))
    cols = ["spectrum_reps", "timing_reps"]
    detail[cols] = detail[cols].fillna(0).astype(int)
    valid = trace.loc[trace.rel.notna()].assign(passed=lambda df: df.rel <= .01)
    detail["ratio_reps"] = valid.groupby(GROUP).size().reindex(detail.index, fill_value=0)
    detail["le_1pct"] = valid.groupby(GROUP).passed.sum().reindex(detail.index)
    detail["vertices"] = 5*detail.index.get_level_values("n")**2
    summary = []
    for n in SIZES:
        for k in KS[1:]:
            row = dict(n=n, vertices=5*n*n, k=k)
            for step in STEPS:
                entry = detail.loc[n, step, k]
                for key in ["trace_reps", "rms_mN", "grad_N", "rel", "timing_reps", "ms"]:
                    row[f"s{step}_{key}"] = entry[key]
            summary.append(row)
    return curves, detail, pd.DataFrame(summary)


def canvas(title, subtitle, labels, y_label):
    mpl.rcParams.update({"font.family": os.getenv("CJK_FONT", "Microsoft YaHei"), "axes.unicode_minus": False})
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 9.4), facecolor="white")
    fig.subplots_adjust(left=.09, right=.966, top=.77, bottom=.148, hspace=.52, wspace=.18)
    fig.text(.053, .922, title, weight="bold", size=21, color=INK)
    fig.text(.054, .862, subtitle, size=12, color=MUTED)
    symbols = [Line2D([], [], color=COLORS[i], lw=2, marker=MARKERS[i],
                      ms=6, mfc="white", mew=1.5) for i in range(len(labels))]
    fig.legend(symbols, labels, loc="upper right", bbox_to_anchor=(.976, .974), ncol=len(labels),
               fontsize=11, columnspacing=1.3, labelcolor=INK, frameon=False, handlelength=1.8)
    for j, ax in enumerate(axes.ravel()):
        ax.set_axisbelow(True)
        ax.set_xlim(-1.5, 121.5)
        ax.set_xticks(KS)
        ax.grid(axis="y", color=GRID, lw=.8)
        for k in KS[1:]:
            ax.axvline(k, color="#B5C7D3", lw=.9, ls=(0, (3, 3)), zorder=0)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=5, labelsize=10, colors=MUTED)
        if j%2 == 0:
            ax.set_ylabel(y_label, color=MUTED, labelpad=9)
        if j >= 2:
            ax.set_xlabel("网络更新次数 K", color=MUTED, labelpad=6)
    return fig, axes.ravel()


def set_scale(axes, values):
    """One shared vertical range. Use a linear section near exact zeros."""
    values = np.asarray(values)
    pos = values[np.isfinite(values) & (values > 0)]
    if not len(pos):
        return
    lo, hi = np.log10([pos.min(), pos.max()])
    pad = max(.14, (hi-lo)*.06)
    lo, hi = lo-pad, hi+pad
    ticks = [v*10.**k for k in range(int(np.floor(lo)), int(np.ceil(hi))+1)
             for v in (1, 2, 5) if 10.**lo <= v*10.**k <= 10.**hi]
    if len(ticks)>7:
        ticks = [10.**k for k in range(int(np.ceil(lo)), int(np.floor(hi))+1)]
        ticks = ticks[::int(np.ceil(len(ticks)/7))]
    zero = (values == 0).any()
    if zero:
        ticks.insert(0, 0.)
    for ax in axes:
        if zero:
            ax.set_yscale("symlog", linthresh=10.**lo)
        else:
            ax.set_yscale("log")
        ax.set_ylim(0. if zero else 10.**lo, 10.**hi)
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))


def panel(ax, title, incomplete, empty):
    ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=10, color=INK)
    if incomplete:
        ax.set_title(incomplete, loc="right", color="#A14D24", fontsize=10, pad=10)
    if empty:
        ax.text(.5, .5, "缺少有效记录", color=MUTED, size=12,
                ha="center", va="center", transform=ax.transAxes)


def plot_curves(curves):
    fig, axes = canvas("网格加密后，增加迭代能降多少残差？",
            "五层布落球    /    固定每个物理步的输入和网络历史，逐次取重复测量的中位数。标记对应四档迭代预算。",
            [f"{n} × {n}" for n in SIZES], "每顶点力残差 RMS  (mN)")
    set_scale(axes, curves.rms_mN)
    for step, ax in zip(STEPS, axes):
        data = curves.xs(step, level="step")
        missing = []
        for j, n in enumerate(SIZES):
            sample = data.loc[n]
            if (sample.trace_reps<EXPECTED).any():
                missing.append(str(n))
            ax.plot(sample.index, sample.rms_mN, color=COLORS[j], lw=1.8,
                    marker=MARKERS[j], markevery=list(KS[1:]), ms=5.4,
                    mfc="white", mew=1.6)
        note = "重复次数不足 3   " + "、".join(missing) if missing else ""
        panel(ax, f"物理步 {step}", note, not data.trace_reps.any())
    fig.text(.054, .038,
        "每种分辨率取一条 K = 15 的基础轨迹。第 0 次为 DAT 处理后的预测。纵轴为梯度二范数除以自由顶点数的平方根，对数刻度。",
        color=MUTED, size=11)
    return fig


def plot_frequency(detail, step=92):
    fig, axes = canvas(f"物理步 {step} 的残差集中在哪些空间尺度？",
        "按初始布料网格上的波长分组。纵轴为各频带的力残差二范数，先在每次测量内合并五层，再取重复测量的中位数。",
        ["长波与均值", "中波", "短波"], "频带残差范数  (N)")
    sample = detail.xs(step, level="step")
    fields = ["long_N", "mid_N", "high_N"]
    set_scale(axes, sample[fields])
    for ax, n in zip(axes, SIZES):
        data = sample.loc[n]
        note = "重复次数不足 3" if (data.spectrum_reps < EXPECTED).any() else ""
        panel(ax, f"{n} × {n}   ·   {5*n*n:,} 个顶点", note, not data.spectrum_reps.any())
        for j, key in enumerate(fields):
            ax.plot(data.index, data[key], lw=2.2, ms=6.6, marker=MARKERS[j],
                    mfc="white", mew=1.8, color=COLORS[j])
    fig.text(.054, .055,
        "长波含每层均值和波长 ≥ 40 cm 的模式，中波为 10 cm 至不足 40 cm，短波 < 10 cm。各频带按平方范数相加。",
        color=MUTED, size=11)
    fig.text(.054, .021,
        "频谱只在五个标记处采样，连线用于读图。残差频谱衡量力的空间分布，不能据此推算相对精确解的位置误差。",
        color=MUTED, size=10.5)
    return fig


def plot_repeats(trace):
    """Compare individual trials, retaining gaps in incomplete sequences."""
    fig, axes = canvas("从同一状态出发，三次求解相差多大？",
        "每格重复求解同一个物理步。纵轴为当前梯度二范数与该次初始梯度二范数之比，对数刻度。紫色虚线标出 1% 诊断阈值。",
        [f"第 {r} 次求解" for r in range(1, EXPECTED+1)], "相对力残差  (%)")
    grids, steps = (101, 151), (70, 92)
    index = pd.MultiIndex.from_product([grids, steps, range(KS[-1]+1)], names=GROUP)
    pct = trace.pivot(index=GROUP, columns="rep", values="rel").reindex(
        index=index, columns=range(1, EXPECTED+1)) * 100
    set_scale(axes, np.r_[pct.to_numpy().ravel(), 1., 100.])
    for ax, (n, step) in zip(axes, [(n, s) for n in grids for s in steps]):
        data = pct.loc[n, step]
        end = data.loc[KS[-1]].dropna()
        note = f"K = 120 时 ≤ 1%     {int((end <= 1.).sum())} / {len(end)} 次"
        if data.isna().any().any():
            note = "部分记录缺失"
        panel(ax, f"{n} × {n}   ·   物理步 {step}", note, data.isna().all().all())
        ax.axhline(1., color=COLORS[3], ls=(0, (5, 3)), lw=1.5, zorder=1.8)
        for j, rep in enumerate(data.columns):
            ax.plot(data.index, data[rep], lw=1.65, color=COLORS[j], marker=MARKERS[j],
                    markevery=list(KS[1:]), ms=5.6, mfc="white", mew=1.5)
    fig.text(.054, .038,
        "各次求解固定初始状态和网络历史，均执行 120 次更新。1% 仅用于比较残差，曲线经过阈值后仍可能反弹。",
        color=MUTED, size=11)
    return fig


def main(src, dest):
    trace = read(src, "trace.csv", TRACE, range(KS[-1]+1))
    curves, detail, summary = collect(src, trace)
    dest.mkdir(exist_ok=True, parents=True)
    detail.to_csv(dest/"detail.csv")
    summary.to_csv(dest/"summary.csv", index=False)
    for figure, name in [(plot_curves(curves), "curves.png"),
                         (plot_repeats(trace), "repeats.png"),
                         (plot_frequency(detail), "frequency.png")]:
        figure.savefig(dest/name, dpi=145)
        plt.close(figure)
    print(detail.groupby("n")[["trace_reps", "spectrum_reps", "timing_reps"]].sum())
    print(summary.round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    main(args.src, args.dest)
