"""Recompute tables, plots and the independent CPU plate check in build/."""
from pathlib import Path
from subprocess import run
import sys

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "research" / "reports"
DATA = ROOT / "research" / "results"
BUILD = ROOT / "build"


def main():
    if not __debug__:
        raise SystemExit("Run without -O to retain scientific assertions.")
    sphere = DATA / "logspherehd01"
    repeat = DATA / "logspherehd02"
    target = BUILD / "logspherehd01"
    grid = DATA / "resk01"
    jobs = [
        ("../log_stress/plate_ref.py",),
        ("resk01/frequency.py",),
        ("resk01/audit.py", grid, DATA / "reskprobe01", BUILD / "resk01"),
        ("resk01/plot.py", grid, BUILD / "resk01"),
        ("logspherehd01/compare_hd.py", sphere, repeat, target),
        ("logspherehd01/curves_hd.py", sphere, target, "--repeat", repeat),
        ("logspherehd01/timeline.py", sphere, repeat, target),
        ("logstress01/plot.py",),
        ("orderplot01/plot.py",),
    ]
    for script, *args in jobs:
        print(f"Running {script}", flush=True)
        run([sys.executable, "-B", REPORTS / script, *args], cwd=ROOT, check=True)
    print(f"Rebuilt analysis in {BUILD}")


if __name__ == "__main__":
    main()
