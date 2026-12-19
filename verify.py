"""Recompute selected results from the released tables. No GPU or simulator required."""

import csv
import json
from collections import defaultdict
from itertools import product
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import median


ROOT = Path(__file__).resolve().parent / "research"
DATA = ROOT / "results"
REPORTS = ROOT / "reports"
REPS = (1, 2, 3)
LAWS = ("native", "log")


def require(condition, context):
    if not condition:
        raise ValueError(context)


def close(value, target, context, tolerance=1e-12):
    if not isclose(float(value), target, abs_tol=tolerance, rel_tol=1e-9):
        raise ValueError(f"{context}: expected {target}, got {value}")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def grid(path, **axes):
    """Index by integer coordinates and reject duplicate or missing measurements."""
    rows = read(path)
    table = {tuple(int(r[key]) for key in axes): r for r in rows}
    require(len(table) == len(rows) and table.keys() == set(product(*axes.values())),
            f"Unexpected or duplicate coordinates in {path}")
    return table


def membrane():
    base = DATA / "study" / "steady"
    cells = dict(n=(16, 32, 64, 128, 256, 512), k=(1, 2, 5, 10, 20, 40, 80), hz=(300,))
    raw = grid(base / "steady_raw.csv", **cells, repeat=range(5))
    summary = grid(base / "steady.csv", **cells)
    for key, row in summary.items():
        trials = [raw[key + (i,)] for i in range(5)]
        for raw_name, aggregate in (("ms", "median_ms"), ("rel", "graph_rel"),
                                    ("error_m", "x_err_m"), ("gap_rel", "graph_gap_rel")):
            close(row[aggregate], median(float(t[raw_name]) for t in trials), (key, aggregate))
        times = [float(t["ms"]) for t in trials]
        close(row["min_ms"], min(times), key)
        close(row["max_ms"], max(times), key)
    for n, k, microns, tol in [(32, 20, .117, .0005), (512, 20, 235.91, .005), (512, 80, 110000, 500)]:
        close(float(summary[n, k, 300]["x_err_m"]) * 1e6, microns, (n, k), tol)
    variants = {"fused": 303, "torch32": 363, "planar": .241, "cap": .0282, "decrease": .0376}
    probes = DATA / "study" / "probes"
    ends = read(probes / "failure_summary.csv")
    curve = read(probes / "failure_curve.csv")
    require(len(ends) == 15 and len(curve) == 1200, "Scale ablations")
    for name, mm in variants.items():
        rows = [r for r in ends if r["variant"] == name]
        require(sorted(int(t["repeat"]) for t in rows) == [0, 1, 2], name)
        for row in rows:
            series = [r for r in curve if r["variant"] == name and r["repeat"] == row["repeat"]]
            require([int(r["k"]) for r in series] == list(range(1, 81)), name)
            for field in ("rel", "x_error_m"):
                close(series[-1][field], float(row[field]), name)
        close(median(float(t["x_error_m"]) for t in rows) * 1000, mm, name, mm * .003)
    print("Membrane: 42 configurations, 210 timing records, 15 scale ablations.")


def resolution():
    steps, budgets = (43, 70, 92, 120), (15, 30, 60, 120)
    counts = dict.fromkeys(budgets, 0)
    worse = []
    endpoints = timings = traces = warmups = 0
    for n in (51, 75, 101, 151):
        base = DATA / "resk01" / f"n{n}"
        starts = grid(base / "start.csv", step=steps, rep=REPS)
        trace = grid(base / "trace.csv", step=steps, rep=REPS, k=range(121))
        metrics = grid(base / "metrics.csv", step=steps, rep=REPS, k=(0, *budgets))
        traces += len(trace)
        endpoints += len(metrics)
        for name, reps in (("warmup", (0,)), ("timing", REPS)):
            times = grid(base / f"{name}.csv", step=steps, rep=reps, k=budgets)
            for (step, rep, k), row in times.items():
                ms = float(row["ms"])
                require(int(row["n"]) == n and int(row["warmup"]) == (rep == 0)
                        and isfinite(ms) and ms > 0, f"{name} {n} {step} {rep} {k}")
            if name == "timing":
                timings += len(times)
            else:
                warmups += len(times)

        for (step, rep, k), row in trace.items():
            label = f"n{n} step {step} repeat {rep} K={k}"
            norm = float(row["grad_N"])
            initial = float(trace[step, rep, 0]["grad_N"])
            require(int(row["n"]) == n and isfinite(norm) and norm >= 0 and initial > 0, label)
            close(row["rel"], norm / initial, label)
            close(row["rms_mN"], 1000 * norm / sqrt(5 * n * n), label)
            if (step, rep, k) in metrics:
                endpoint = metrics[step, rep, k]
                flags = ("inside", "same", "other", "body_active", "body_excluded", "uncertain")
                require(int(endpoint["n"]) == n and endpoint["checked"] == "1"
                        and all(int(endpoint[f]) == 0 for f in flags), f"Geometry flags: {label}")
                for field in ("grad_N", "rel", "rms_mN"):
                    close(endpoint[field], float(row[field]), f"{field}: {label}")

        for step in steps:
            for field in ("state_sha256", "prepared_sha256"):
                hashes = {starts[step, rep][field] for rep in REPS}
                require(len(hashes) == 1 and len(next(iter(hashes))) == 64, f"{field} n{n} step {step}")
            medians = {}
            for k in budgets:
                ratios = [float(trace[step, rep, k]["rel"]) for rep in REPS]
                counts[k] += max(ratios) <= 0.01
                medians[k] = median(ratios)
            if medians[120] >= medians[15]:
                worse.append((n, step))
                close(100 * medians[15], 12.99, "K=15 percent", 0.005)
                close(100 * medians[120], 27.04, "K=120 percent", 0.005)
    require((traces, endpoints, timings, warmups) == (5808, 240, 192, 64), "Resolution totals")
    require(list(counts.values()) == [8, 9, 10, 11] and worse == [(151, 92)], "Budget results")
    print(f"Resolution: {traces} diagnostics, {endpoints} endpoints, {timings} timed steps, "
          f"{warmups} warmups. All 3 repeats <= 1% (K: states): {counts}.")
    print("  Median residual decreased in 15/16 states. Exception: n=151, step 92.")


def sphere():
    batches = ((51, "logspherehd01/low"), (101, "logspherehd01"), (101, "logspherehd02"))
    series = defaultdict(list)
    failures = []
    for n, batch in batches:
        for law in LAWS:
            base = DATA / batch / law
            runs = json.loads((base / "runs.json").read_text(encoding="utf-8"))
            require([r["trial"] for r in runs] == [0, *REPS], base)
            for run in runs[1:]:
                trial = run["trial"]
                path = base / f"steps_{trial}.csv"
                rows = read(path)
                require(run["requested"] == 150 and len(rows) == run["completed"] <= 150, path)
                for i, row in enumerate(rows, 1):
                    require(int(row["step"]) == i and float(row["initial_N"]) > 0, path)
                    close(row["rel"], float(row["grad_N"]) / float(row["initial_N"]), path)
                close(sum(float(r["ms"]) for r in rows), 1000 * run["seconds"], path, 1e-4)
                if len(rows) < 150:
                    failures.append((batch, law, trial, run["failure"]))
                else:
                    require(run["failure"] is None, path)
                series[n, law].append(rows)

    # Intersect the completed contact intervals, including the truncated run.
    runs = [rows for group in series.values() for rows in group]
    first = [next(int(r["step"]) for r in rows if float(r["body_J"]) > 0) for rows in runs]
    start, stop = max(first), min(map(len, runs))
    require(len(runs) == 18 and set(first) == {42} and stop == 47, "Common contact window")
    targets = {(51, "native"): 0.810, (51, "log"): 0.833,
               (101, "native"): 2.127, (101, "log"): 1.650}
    for key, group in series.items():
        samples = [float(r["grad_N"]) for rows in group for r in rows[start - 1:stop]]
        close(median(samples), targets[key], f"Common-window residual {key}", 0.0005)
    for law, value in zip(LAWS, (0.7168, 0.5708)):
        close(series[101, law][0][112]["grad_N"], value, "Preview frame", 5e-5)
    require(len(failures) == 1 and failures[0][:3] == ("logspherehd01", "log", 3), "Sphere failure")
    failure = failures[0][3]
    candidate, = read(REPORTS / "logspherehd01" / "failed_candidates.csv")
    require((candidate["source"], candidate["law"], int(candidate["trial"])) == failures[0][:3],
            "Failed candidate identity")
    for field, value in (("step", 48), ("iteration", 4), ("reason", "invalid_gap")):
        require(failure[field] == value and candidate[field] == str(value), field)
    close(candidate["gap_m"], failure["gap_m"], "Frozen gap")
    close(failure["gap_m"] * 1e6, -1.274, "Frozen gap (um)", 0.0005)
    close(float(candidate["body_dist_mm"]) * 1000, 20.15, "Mesh distance (um)", 0.005)
    print(f"Sphere: {len(runs)} trajectories, common steps {start}-{stop}. "
          "101x101 completed 6/6 native, 5/6 log. Log stopped at step 48, update 4.")


def plates():
    base = REPORTS / "logstress01"
    trials = read(base / "trials.csv")
    failures = read(base / "failed.csv")
    short = {(r["case"], r["law"], r["trial"], int(r["completed"]) + 1)
             for r in trials if int(r["completed"]) < int(r["requested"])}
    failed = {(r["case"], r["law"], r["trial"], int(r["step"])) for r in failures}
    require(len(trials) == 90 and short == failed and len(failed) == len(failures) == 7,
            "Stress-test failure records")
    width, radius, stiffness = 0.0004, 0.002, 1000
    mass, h = 4 * 0.24**2, 1 / 300
    cap = 81 * stiffness * (radius**2 - (radius - width)**2) / radius
    close(cap, 58.32, "Native net support cap")
    rows = read(base / "plates.csv")
    # Each pair is the median residual norm and median net support in N.
    targets = {0.5: ((0.00368, 32.0295), (0.04407, 34.0495)),
               3.0: ((17.88967, 57.5028), (0.05341, 205.3950))}
    for speed, expected in targets.items():
        demand = mass * (h * speed - width / 2) / h**2
        lower_bound = max(0, demand - cap) / sqrt(81)
        for law, (residual, net) in zip(LAWS, expected):
            group = [r for r in rows if r["law"] == law and float(r["speed"]) == speed
                     and float(r["gap_mm"]) == 0.4]
            require(sorted(int(r["trial"]) for r in group) == list(REPS), (speed, law))
            for row in group:
                source = DATA / "logstress01" / law / row["case"] / f"steps_{row['trial']}.csv"
                steps = read(source)
                require([int(t["step"]) for t in steps] == list(range(1, 13)), source)
                close(row["final_N"], float(steps[0]["grad_N"]), source)
                close(row["net_N"], float(steps[0]["body_y_N"]), source)
                close(row["native_net_limit_N"], cap, "Net support cap")
                close(row["min_demand_N"], demand, "Inertial demand", 1e-5)
                close(row["native_gradient_bound_N"], lower_bound, "Gradient bound", 1e-6)
                # The net comes from the solver gradient. Plate loads are recomputed in FP64.
                close(row["net_N"], float(row["lower_N"]) - float(row["upper_N"]), "Net force", 3e-5)
            close(median(float(r["final_N"]) for r in group), residual, (speed, law), 5e-6)
            close(median(float(r["net_N"]) for r in group), net, (speed, law), 5e-5)
    print("Plates: 0.4 mm, 3 m/s demand >= 203.21 N vs native cap 58.32 N. "
          "Both speeds and 7 stress-test failures checked.")


def cpu():
    summary = {}
    neural_steps = 0
    classic = ("PCG", "C_PCG", "PCG4", "C_PCG4", "NewtonCG")
    neural = ("S20", "S_C0", "S_C5", "S_C5_carry", "S_C20")
    for name, hz, sizes, arms in (("ordertrack01", 120, (64, 128), classic + neural),
                                  ("ordertrack02", 300, (64,), classic)):
        base = DATA / name
        configs = set(product(sizes, (hz,), arms))
        steps = hz // 20  # 50 ms
        by_run = defaultdict(list)
        for row in read(base / "steps.csv"):
            key = int(row["n"]), int(row["hz"]), row["arm"], int(row["repeat"])
            by_run[key].append(row)
        totals = defaultdict(list)
        for run in read(base / "runs.csv"):
            cfg = int(run["n"]), int(run["hz"]), run["arm"]
            rep = int(run["repeat"])
            key = (*cfg, rep)
            rows = by_run.pop(key)
            require(cfg in configs and rep in (0, *REPS), key)
            require(int(run["steps"]) == steps and float(run["duration_ms"]) == 50, key)
            require([int(r["step"]) for r in rows] == list(range(1, steps + 1)), key)
            hits = sum(float(r["rel"]) <= 0.01 and float(r["um"]) <= 1 for r in rows)
            rescues = sum(int(r["extra_newton"]) > 0 for r in rows)
            require(int(run["hit_steps"]) == hits and int(run["recovery_steps"]) == rescues, key)
            close(run["peak_um"], max(float(r["um"]) for r in rows), key)
            close(run["total_ms"], float(run["setup_ms"]) + float(run["track_ms"]), key)
            for field in ("static_cg", "newton_cg"):
                require(int(run[field]) == sum(int(r[field]) for r in rows), key)
            if rep:
                totals[cfg].append(run)
            if rep and cfg[2] in neural:
                require(all(int(r["nn_calls"]) == 20 and float(r["pre_rel"]) > 0.01 for r in rows), key)
                require(rescues == steps, key)
                if rep == 1:  # Count each candidate once across repeats.
                    neural_steps += rescues
        require(not by_run and len(totals) == len(configs), base)
        for row in read(base / "summary.csv"):
            cfg = int(row["n"]), int(row["hz"]), row["arm"]
            configs.remove(cfg)
            require(len(totals[cfg]) == int(row["repeats"]) == 3, cfg)
            for field in ("peak_um", "hit_steps", "static_cg", "newton_cg", "recovery_steps", "total_ms"):
                close(row[field], median(float(r[field]) for r in totals[cfg]), (cfg, field))
            summary[cfg] = row
        require(not configs, base)
    require(len(summary) == 25 and neural_steps == 60, "CPU totals")
    for arm, peak, hits, static, newton, total in (
            ("PCG", 1.540, 2, 668, 1431, 1539.9), ("C_PCG", 0.975, 6, 420, 2074, 2028.1)):
        row = summary[128, 120, arm]
        close(row["peak_um"], peak, arm, 0.0005)
        close(row["total_ms"], total, arm, 0.05)
        require(tuple(int(row[k]) for k in ("hit_steps", "static_cg", "newton_cg"))
                == (hits, static, newton), arm)
    print("CPU: 25 configurations. All 60 neural candidates needed Newton-CG finishing. "
          "128x128 at 120 Hz: PCG passed 2/6 steps, C_PCG passed 6/6.")


if __name__ == "__main__":
    for check in (membrane, resolution, sphere, plates, cpu):
        try:
            check()
        except (OSError, ValueError, KeyError, TypeError, csv.Error, StopIteration) as error:
            raise SystemExit(f"FAIL [{check.__name__}]: {error}") from error
    print("PASS: selected numerical claims match the archived tables.")
