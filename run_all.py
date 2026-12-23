"""Reproduce Q1, Q2, Q3 and every report figure using only local data."""
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    env = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for name in ("pvod.py", "evaluate_q3.py", "figures.py"):
        print(f"\nRunning {name}", flush=True)
        subprocess.run([sys.executable, "-B", name], check=True, cwd=root, env=env)
    print("\nDone. See results/ for metrics, predictions and plots.")


if __name__ == "__main__":
    main()
