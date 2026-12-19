"""CPU comparison of the 101- and 51-point grids. Run curves_hd.py SRC DEST."""
import argparse
import csv
import json
from pathlib import Path
import os

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

BASE = Path(__file__).resolve().parents[2]/"results"/"logcompare01"
LAWS = ("native", "log")
GRIDS = (101, 51)
K = np.arange(16)
INK, MUTED = "#132E45", "#536A7B"
COLORS = ("#1563AD", "#C75220")


def read(file):
    with file.open(encoding="utf-8-sig", newline="") as fp:
        return list(csv.DictReader(fp))


def trial(folder, t, info, archived):
    n = info["completed"]
    if archived:
        raw = read(folder/f"trial_{t}.csv")
        assert [(int(r["step"]), int(r["iteration"])) for r in raw] == [
            (step, k) for step in range(1, n+1) for k in K]
        a = np.array([float(r["grad_N"]) for r in raw]).reshape(n, 16)
        steps = raw[15::16]
    else:
        raw = read(folder/f"grad_{t}.csv")
        steps = read(folder/f"steps_{t}.csv")
        assert [int(r["step"]) for r in raw] == list(range(1, n+1))
        a = np.array([[float(r[f"k{k}"]) for k in K] for r in raw]).reshape(n, 16)
    assert [int(r["step"]) for r in steps] == list(range(1, n+1))
    assert np.allclose([float(r["t_s"]) for r in steps], np.arange(1, n+1)/300)
    for key, col in (("initial_N", 0), ("grad_N", -1)):
        assert np.allclose([float(r[key]) for r in steps], a[:, col])
    assert np.isfinite(a).all() and (a >= 0).all()
    # The 51-point files record all iterations. Use accepted endpoints for both grids.
    def first(test):
        return next((int(row["step"]) for row in steps if test(row)), None)

    contacts = dict(
        ball=first(lambda s: float(s["body_J"]) > 0 and float(s["ball_mm"]) < 2),
        body=first(lambda s: float(s["body_J"]) > 0),
        cloth=first(lambda s: float(s["cloth_J"]) > 0),
        floor=first(lambda s: float(s["body_J"]) > 0 and float(s["floor_mm"]) < 2),
    )
    return a, contacts, info


def load(src, repeat=None):
    records = {}
    config = plan = None
    has_low = all((src/"low"/law/"steps_3.csv").is_file() for law in LAWS)
    for size in GRIDS:
        for arm, law in enumerate(LAWS):
            archived = size == 51 and not has_low
            folder = (src/law if size == 101 else
                      BASE/"ab"[arm] if archived else src/"low"/law)
            meta = json.loads((folder/"meta.json").read_text())
            assert meta["external_dat"] and meta["law"] == law
            assert meta["plan"]["scene"].pop("resolution") == size
            assert meta["plan"]["scene"]["layers"] == 5
            assert meta.get("vertices", 5*size**2) == 5*size**2
            assert config is None or (config == meta["config"] and plan == meta["plan"])
            config, plan = meta["config"], meta["plan"]
            runs = json.loads((folder/"runs.json").read_text())
            assert [r["trial"] for r in runs] == [0, 1, 2, 3]
            assert all(r["requested"] == 150 for r in runs)
            for run in runs:
                run["source"] = "logcompare01" if archived else ("low" if size == 51 else "high")
            records[size, law] = [trial(folder, t, runs[t], archived) for t in (1, 2, 3)]
            if size==101 and repeat is not None:
                ext=repeat/law
                rerun=json.loads((ext/"runs.json").read_text())
                assert len(rerun)==4
                for t in (1,2,3):
                    rerun[t]["trial"]=t+3
                    records[size,law].append(trial(ext,t,rerun[t],False))
                runs[1]["source"]="high+repeat"
    return records


def aggregate(records):
    all_runs = [r for runs in records.values() for r in runs]
    end = min(len(a) for a, _, _ in all_runs)
    hits = [c["ball"] for _, c, _ in all_runs]
    post_hit = all(s is not None and s <= end for s in hits)
    begin = max(hits) if post_hit else 1
    rows, groups = [], {}
    for (size, law), runs in records.items():
        failures = []
        for a, _, info in runs:
            f = info["failure"]
            if f or len(a) < info["requested"]:
                f = f or {}
                failures.append(f'{info["trial"]}@{f.get("step",len(a)+1)}:{f.get("reason","short")}')
        v = 5*size**2
        meta = dict(resolution=size, law=law, vertices=v, source=runs[0][2]["source"],
                    completed_trials=len(runs)-len(failures),
                    completed_steps=";".join(str(len(a)) for a, _, _ in runs),
                    failures=";".join(failures), requested_steps=150)
        for name in ("ball", "body", "cloth", "floor"):
            meta[f"first_{name}_steps"] = ";".join(str(c[name] or "-") for _, c, _ in runs)
        d = np.vstack([a[begin-1:end] for a, _, _ in runs])
        ratio = d[d[:, 0] > 0]
        ratio = ratio / ratio[:, :1]
        meta.update(window="post_hit" if post_hit else "prefix_only", common_end=end,
                    window_start=begin if end else None, window_end=end, n=len(d), n_rel=len(ratio))
        for k in K:
            rows.append(dict(**meta, k=k, median_N=np.median(d[:, k]) if len(d) else None,
                             median_rms_N=np.median(d[:, k])/np.sqrt(v) if len(d) else None,
                             median_rel=np.median(ratio[:, k]) if len(ratio) else None,
                             le_1pct=int(np.sum(ratio[:, k] <= .01)),
                             p95_N=np.quantile(d[:, k], .95) if len(d) else None))
        groups[size, law] = rows[-16:]
    return groups, rows


def scale(ax, curves, pct):
    positive = curves[np.isfinite(curves) & (curves > 0)]
    if len(positive) == 0:
        return
    lo, hi = np.log10([positive.min(), positive.max()])
    pad = max(.15, (hi-lo)*.08)
    lo, hi = lo-pad, hi+pad
    ticks = [b*10.**i for i in range(int(np.floor(lo)), int(np.ceil(hi))+1)
             for b in (1, 2, 5) if 10**lo <= b*10.**i <= 10**hi]
    if len(ticks) > 7:
        ticks = [10.**i for i in range(int(np.ceil(lo)), int(np.floor(hi))+1)]
    if (curves == 0).any():
        ax.set_yscale("symlog", linthresh=10**lo)
        ax.set_ylim(0, 10**hi)
        ticks.insert(0, 0.)
    else:
        ax.set_yscale("log")
        ax.set_ylim(10**lo, 10**hi)
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(FixedLocator([]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}" + ("%" if pct else "")))


def plot(groups, output):
    mpl.rcParams.update({"font.family": os.getenv("CJK_FONT", "Microsoft YaHei"), "axes.unicode_minus": False,
                        "figure.facecolor": "white"})
    fig = plt.figure(figsize=(15, 9.2))
    fig.text(.044, .926, "五层布落球   /   网格加密后的收敛表现", size=22, color=INK, weight="bold")
    handles = [Line2D([0], [0], color=c, lw=2.3, marker=m, ls=l, markersize=5.5)
               for c, m, l in zip(COLORS, ("o", "D"), ("-", "--"))]
    fig.legend(handles, ["NeDO 原版", "IPC log barrier"], loc="upper right",
               bbox_to_anchor=(.97, .968), ncol=2, labelcolor=INK, fontsize=12, frameon=False)
    meta = groups[101, "native"][0]
    end = meta["window_end"]
    if meta["window"] == "post_hit":
        period = f'共同撞球时段从第 {meta["window_start"]} 步至第 {end} 步'
    elif end:
        period = f"无共同撞球时段，仅展示前 {end} 步"
    else:
        period = "没有共同完成的物理步，无法比较收敛"
    fig.text(.045, .877, f"{period}    ·    各方法逐次取中位数，高分辨率 {meta['n']} 个样本，低分辨率 {groups[51,'native'][0]['n']} 个样本    ·    每步 15 次更新",
             color=MUTED, size=12)
    layout = fig.add_gridspec(2, 3, left=.083, right=.964, top=.722, bottom=.125,
                              wspace=.29, hspace=.86)
    for row, size in enumerate(GRIDS):
        native, log = [groups[size, law][0] for law in LAWS]
        y = .804-row*.390
        fig.text(.044, y, f"{size} × {size}    /    共 {5*size**2:,} 个自由顶点", size=15, weight="bold", color=INK)
        if native["failures"] or log["failures"]:
            total=len(log["completed_steps"].split(";"))
            note = f"完成 150 步    原版 {native['completed_trials']}/{total} 轮    势垒 {log['completed_trials']}/{total} 轮"
            fig.text(.956, y, note, ha="right", size=11, color="#A94B18")
        else:
            fig.text(.956, y, f"两组均完成 {native['completed_trials']} 轮，每轮 150 步", ha="right", size=11, color=MUTED)
    for col, (key, name, mul) in enumerate([
            ("median_N", "绝对残差 (N)", 1.),
            ("median_rms_N", "每顶点力残差 RMS (mN)", 1.e3),
            ("median_rel", "相对残差", 100.)]):
        values = np.array([[[entry[key] for entry in groups[size, law]] for law in LAWS]
                           for size in GRIDS], dtype=float)*mul
        for row in range(2):
            ax = fig.add_subplot(layout[row, col])
            ax.set_xlim(-.3, 15.3)
            ax.set_xticks([0, 3, 6, 9, 12, 15])
            ax.spines[:].set_visible(False)
            ax.tick_params(axis="both", colors=MUTED, labelsize=10.5, length=0, pad=5)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#D9E3EB", lw=.85)
            ax.set_title(name, size=12, weight="bold", loc="left", color=INK, pad=10)
            if row:
                ax.set_xlabel("网络更新次数", color=MUTED, labelpad=6, fontsize=10.5)
            if not np.isfinite(values[row]).any():
                ax.set_yticks([])
                ax.text(.5, .5, "无有效记录", color=MUTED, transform=ax.transAxes, ha="center")
                continue
            scale(ax, values, col == 2)
            for j, curve in enumerate(values[row]):
                ax.plot(K, curve, color=COLORS[j], ls=("-", "--")[j], lw=2.2, marker="oD"[j],
                        ms=4.2, markerfacecolor=("white" if j else COLORS[j]), markeredgewidth=1.)
                if np.isfinite(curve[-1]):
                    label = f"{curve[-1]:.3g}" + ("%" if col == 2 else "")
                    ax.text(.98, .915-j*.140, label, color=COLORS[j], transform=ax.transAxes,
                            fontsize=11, weight="bold", va="top", ha="right",
                            bbox={"boxstyle":"round,pad=.07", "fc":"white","ec":"none","alpha":.84})
    fig.text(.044, .021, "同列共用对数刻度。右上角为步末中位数。RMS 为绝对残差除以自由顶点数的平方根。相对残差逐步除以各自第 0 次的值，再取中位数。",
             color=MUTED, size=10.5)
    fig.savefig(output, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--repeat", type=Path)
    args = parser.parse_args()
    groups, rows = aggregate(load(args.src,args.repeat))
    args.dest.mkdir(parents=True, exist_ok=True)
    with (args.dest/"convergence.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(groups, args.dest/"curves.png")
    for group in groups.values():
        print(group[-1])
