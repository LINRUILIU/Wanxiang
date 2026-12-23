"""Compare any fit/predict implementation against the same 60 baseline cases."""
import argparse
import importlib.util
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
STUDENT = ROOT / "Wanxiang_PV_Student"
KEYS = ["train_days", "site", "date"]
KNOWN = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", type=Path, nargs="?", default=STUDENT / "solution.py")
    args = parser.parse_args()
    sys.path.insert(0, str(args.candidate.resolve().parent))
    spec = importlib.util.spec_from_file_location("candidate", args.candidate)
    candidate = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = candidate
    spec.loader.exec_module(candidate)
    archive = ROOT / "output/baseline_v1.zip"
    if archive.is_file():
        with ZipFile(archive) as z, z.open("results/q3/cases.csv") as f:
            ref = pd.read_csv(f)
    else:
        # Standalone replay of the unpacked snapshot.
        ref = pd.read_csv(ROOT / "results/q3/cases.csv")
    raw = pd.read_csv(STUDENT / "train.csv", parse_dates=["time"])
    rows = []
    for day in (205,237,269,301,333):
        cut = raw.time.min() + pd.Timedelta(days=day)
        model = candidate.fit(raw.loc[raw.time < cut].copy())
        for site, d in raw[raw.time >= cut].groupby("site"):
            for i in range(4):
                eight = d.iloc[i * 768:(i+1) * 768]
                h, f = eight.iloc[:-96].copy(), eight.iloc[-96:][KNOWN].copy()
                target = eight.power_mw.to_numpy()[-96:]
                pred = np.asarray(candidate.predict(model, h, f), float)
                if pred.shape != (96,) or not np.isfinite(pred).all():
                    raise ValueError("Expected 96 finite values")
                loss = np.abs(pred - target).mean() * 100 / eight.capacity_mw.iloc[0]
                rows.append(dict(train_days=day, site=site, date=str(eight.time.iloc[-1].date()),
                                 candidate=loss))
    paired = ref[["phase", *KEYS, "OriginalRidge", "Proposed"]].rename(
        columns={"Proposed":"v1"}).merge(pd.DataFrame(rows), on=KEYS, validate="one_to_one")
    if len(paired) != 60:
        raise ValueError("Baseline and candidate time splits do not match")
    paired["delta_pp"] = (paired.candidate - paired.v1).round(12)
    print("nMAE (%), delta in percentage points. Negative delta = improvement over v1.")
    for group in (["phase"], ["phase", "site"]):
        print(paired.groupby(group)[["OriginalRidge","v1","candidate","delta_pp"]].mean()
              .to_string(float_format=lambda v: f"{v:.5f}"))


if __name__ == "__main__":
    main()
