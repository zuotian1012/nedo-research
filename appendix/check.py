"""Audit the tables in this appendix using only the Python standard library."""

import csv
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent


def read(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, label):
    if not condition:
        raise ValueError(f"Inconsistent data: {label}")


def grouped(name):
    groups = defaultdict(list)
    for row in read("history2/" + name):
        groups[row["case"], row["mult"], row["method"]].append(row)
    return groups


def plane():
    summary = grouped("summary.csv")
    steps = grouped("iterations.csv")
    repeats = grouped("repeats.csv")
    require(summary.keys() == steps.keys() == repeats.keys(), "plane keys")
    require(len(summary) == 36, "plane configurations")
    defaults = {"M3": (80, 769, 169.58), "M3s": (27, 33, 34.64),
                "M4b": (27, 64, 35.63), "M2": (8, 10, 1.34)}
    passed = Counter()
    for key, (row,) in summary.items():
        case, mult, method = key
        seq = steps[key]
        require([int(r["it"]) for r in seq] == list(range(1, int(row["steps"]) + 1)), key)
        require(all(r["status"] == "accepted" and float(r["after"]) < float(r["before"])
                    for r in seq), key)
        trials = sum(int(r["trials"]) for r in seq)
        require(trials == int(row["total_trials"]), key)
        residual = float(seq[-1]["r_after"])
        require(residual == float(row["r"]), key)
        require((residual <= 1e-3) == (row["status"] == "converged"), key)
        require((case == "n13") == (row["approximate_ref"] == "True"), key)
        passed[method] += int(residual <= 1e-3)
        require(sorted(int(r["run"]) for r in repeats[key]) == [1, 2, 3], key)
        require(all(float(r["residual"]) == residual for r in repeats[key]), key)
        times = [float(r["ms"]) for r in repeats[key]]
        require([min(times), median(times), max(times)] ==
                [float(row[c]) for c in ("min_ms", "median_ms", "max_ms")], key)
        if (case, mult) == ("base", "1"):
            require((len(seq), trials, round(median(times), 2)) == defaults[method], key)
            print(f"{method}: {len(seq)} updates, {trials} trials, "
                  f"r={residual:.3g}, median={median(times):.2f} ms")
    require(dict(passed) == {"M3": 3, "M3s": 9, "M4b": 9, "M2": 9}, "plane counts")
    print("Plane, passed out of nine:", dict(passed))


def sphere():
    summary = {r["method"]: r for r in read("sphere/summary.csv")}
    for method, pn in (("newton", 91), ("plain", 83), ("feedback", 93)):
        row = summary[method]
        frames = read(f"sphere/{method}/timings.csv")
        require([int(f["frame"]) for f in frames] == list(range(1, 8)), method)
        require(int(frames[-1]["pn"]) == int(row["pn"]) == pn, method)
        require(all(int(f["attempted"]) == 0 for f in frames[:6]), method)
        if method == "newton":
            require(int(frames[-1]["attempted"]) == 0, method)
            continue
        seq = read(f"sphere/{method}/neural.csv")
        require([int(r["step"]) for r in seq] == list(range(1, 31)), method)
        require(all(r["frame"] == "7" and r["status"] == "accepted" and
                    float(r["E0"]) > float(r["E1"]) for r in seq), method)
        require(int(row["accepted"]) == int(frames[-1]["accepted"]) == len(seq), method)
        require(sum(int(r["trials"]) for r in seq) == int(row["trials"]) == 30, method)
        limited = sum(float(r["feasible"]) < 1 for r in seq)
        require(limited == {"plain": 28, "feedback": 26}[method], method)
        require(seq[0]["E0"] == row["energy_before"] and seq[-1]["E1"] == row["energy_after"], method)
    print("C-IPC frame 7, Newton iterations:", {k: int(v["pn"]) for k, v in summary.items()})


def progressive():
    # Free mass is 7/8 of 0.0128 kg on the 5 x 5 fine mesh.
    mass = 0.0112
    steps = read("pd/steps.csv")
    summary = {r["case"]: r for r in read("pd/summary.csv") if r["scene"] == "plane"}
    expected = {"ref": (5.48e-10, 4.02e-22, 7.45e12, 6),
                "k2": (7.87e-10, 9.82e-20, 1.88e9, 0),
                "k1": (1.01e-9, 4.16e-10, 2.43, 0)}
    for budget, target in expected.items():
        name = "velpro_" + budget
        group = [r for r in steps if r["run"] == "plane_" + name]
        require([int(r["frame"]) for r in group] == list(range(1, 17)), name)
        require(summary[name]["parent"] == "preview_ref", name)
        require(not group[0]["eq12_ratio"], name)
        values = []
        small = 0
        for row in group[1:]:
            num = mass * float(row["r_direct_m"]) ** 2 / 4
            den = mass * float(row["r_velpro_m"]) ** 2
            small += int(float(row["r_velpro_m"]) <= 1e-10)
            # Rounded RMS diagnostics can differ slightly from the stored norms.
            saved = tuple(float(row["eq12_" + k]) for k in ("num", "den", "ratio"))
            for actual, stored in zip((num, den, num / den), saved):
                require(math.isclose(actual, stored, rel_tol=1e-7), (name, row["frame"]))
            values.append((saved[0], saved[1], saved[0] / saved[1]))
        medians = tuple(median(column) for column in zip(*values))
        for key, value in zip(("num", "den", "ratio"), medians):
            require(math.isclose(value, float(summary[name]["median_eq12_" + key])), name)
        require(tuple(float(f"{x:.3g}") for x in medians) + (small,) == target, name)
        print(f"PD++ {budget}: num={medians[0]:.3g}, den={medians[1]:.3g}, "
              f"median ratio={medians[2]:.3g}, small={small}/15")


if __name__ == "__main__":
    plane()
    sphere()
    progressive()
    print("PASS: appendix tables")
