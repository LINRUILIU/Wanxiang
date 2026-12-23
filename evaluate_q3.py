"""Q3: chronological development, paired evaluation and offline interface tests."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "Wanxiang_PV_Student"
OUT = ROOT / "results/q3"
sys.path.insert(0, str(PKG))
import solution as sol
import original_ridge as ridge

KNOWN = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
LABELS = ["SeasonalNaive", "OriginalRidge", "ResponseOnly", "LevelV1",
          "NoHistory", "NoProfile", "Proposed"]
W0, W1, W2 = (1., .5, 0., 0.), sol.WEIGHTS, (1., .5, .6, .4)


def validate_source():
    digests = {
        "run.py": "707fcc7cef9b00340715a107bdee42982b26ab0ae95f6ff0ac5e788cb762108d",
        "original_ridge.py": "b0d1d43c5f93d89425060781daf8e2bebc9d7556c1c18e1bd5977b2adeff6991",
        "train.csv": "31688eb558c9122e65b9626cdd1c464d13d767d589b6823dc4428dcb6df8b30a",
    }
    for name, expected in digests.items():
        content = (PKG / name).read_bytes()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Check original student file {name}")
    df = pd.read_csv(PKG / "train.csv", parse_dates=["time"])
    assert set(df.site) == {"A", "B", "C"} and not df.isna().any().any()
    for _, d in df.groupby("site"):
        assert pd.DatetimeIndex(d.time).equals(pd.date_range("2025-01-01", periods=365*96, freq="15min"))
        assert d.capacity_mw.nunique() == 1
    return df


def split(df, day, dense=False):
    """day = number of complete days for fit. Return case triples; labels stay separate."""
    start = df.time.min() + pd.Timedelta(days=day)
    train = df[df.time < start]
    cases = []
    for _, d in df.groupby("site"):
        for j in (range(32) if dense else range(7, 32, 8)):
            a = (day + j) * 96
            h, f = d.iloc[a-672:a], d.iloc[a:a+96]
            assert len(h) == 672 and len(f) == 96 and h.time.max() < f.time.min()
            assert train.time.max() < f.time.min()
            if not dense:
                assert h.time.min() >= start
            cases.append((h, f[KNOWN], f.power_mw.to_numpy()))
    return train, cases


def screen(df):
    # Development only. Daily cutting gives overlapping past histories, not repeated targets.
    grids = []
    for w, k, a in product([W0, W1, (1., 0., .6, 0.)], (12,24,48), (.5,.8,1.)):
        grids.append(("level", 0., w, k, a, 0.))
    for e, w, k, (a, b) in product((0.,.25,.5), (W0,W1,W2), (24,48),
                                    ((.8,0.),(.8,.5),(.8,1.),(.5,1.))):
        grids.append(("profile", e, w, k, a, b))
    rows = []
    for day in (80,112,144):
        train, cases = split(df, day, dense=True)
        for e in (0.,.25,.5):
            model = sol.fit_variant(train, e)
            for stage, exponent, w, k, a, b in grids:
                if e != exponent:
                    continue
                losses = []
                for h, f, y in cases:
                    p = sol.predict_variant(model, h, f, weights=w, k=k, share=a, shape=b)
                    losses.append(np.abs(y - p).mean() * 100 / f.capacity_mw.iloc[0])
                rows.append(dict(stage=stage, exponent=e, weights=str(w), k=k, share=a,
                                 shape=b, train_days=day, nMAE=np.mean(losses)))
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "development_folds.csv", index=False)
    table = (table.groupby(["stage","exponent","weights","k","share","shape"], as_index=False)
             .nMAE.mean().sort_values(["stage","nMAE"]))
    table.to_csv(OUT / "development.csv", index=False)
    print("Development winners (fixed before the final run)")
    print(table.groupby("stage").head(1).to_string(index=False))
    winner = table.loc[table.stage=="profile"].iloc[0]
    assert tuple(winner[["exponent","weights","k","share","shape"]]) == (
        sol.EXPONENT, str(sol.WEIGHTS), sol.K, sol.SHARE, sol.SHAPE)


def daily_diagnostics(train):
    """Estimate persistence on observable proxies only, separately per station."""
    stats = []
    for site, f in train.groupby("site"):
        g = f.lmd_ghi.to_numpy().reshape(-1,96)
        s = sol.intensity(g)
        hi = s > np.median(s)
        stats.append(dict(site=site, days=len(s), lag1=np.corrcoef(s[1:], s[:-1])[0,1],
                          threshold=np.median(s), p_high_after_low=hi[1:][~hi[:-1]].mean(),
                          p_high_after_high=hi[1:][hi[:-1]].mean()))
    pd.DataFrame(stats).to_csv(OUT / "state_persistence.csv", index=False)


def evaluate(df):
    rows, curves = [], []
    for d in (205,237,269,301,333):
        train, cases = split(df, d)
        if d == 333:
            daily_diagnostics(train)
        r = ridge.fit(train)
        m = sol.fit(train)
        first = sol.fit_variant(train, exponent=0.)
        before = pickle.dumps(m)
        for hist, f, y in cases:
            cap = f.capacity_mw.iloc[0]
            preds = {
                "SeasonalNaive": hist.power_mw.to_numpy()[-96:],
                "OriginalRidge": ridge.predict(r, hist, f),
                "ResponseOnly": sol.predict_variant(m, hist, f, share=0.),
                "LevelV1": sol.predict_variant(first, hist, f, shape=0.),
                "NoHistory": sol.predict_variant(m, hist, f, weights=W0),
                "NoProfile": sol.predict_variant(m, hist, f, shape=0.),
                "Proposed": sol.predict(m, hist, f),
            }
            for p in preds.values():
                assert p.shape == (96,) and np.isfinite(p).all() and (0 <= p).all() and (p <= cap).all()
            phase = "default" if d == 333 else "extra"
            errors = {k: np.mean(np.abs(v-y))*100/cap for k,v in preds.items()}
            rows.append(dict(phase=phase, train_days=d, train_end=train.time.max(),
                             site=f.site.iloc[0], date=f.time.iloc[0].date(), **errors))
            curves.append(pd.DataFrame(dict(phase=phase, site=f.site.iloc[0], time=f.time.to_numpy(),
                        capacity_mw=cap, actual_mw=y, **preds)))
        assert pickle.dumps(m) == before, "Prediction mutated fitted state"
        for (h,f,_), saved in zip(reversed(cases), reversed(curves[-len(cases):])):
            np.testing.assert_allclose(sol.predict(m,h,f), saved.Proposed, atol=0.,rtol=0.)
    loss = pd.DataFrame(rows)
    records = pd.concat(curves, ignore_index=True)
    assert not records.duplicated(["site","time"]).any()
    records.to_csv(OUT / "predictions.csv", index=False)
    loss.to_csv(OUT / "cases.csv", index=False)
    summary = []
    for phase, block in loss.groupby("phase"):
        site = block.groupby("site")[LABELS].mean()
        for name in LABELS:
            summary.append(dict(phase=phase, model=name, cases=len(block), **site[name].to_dict(),
                                nMAE=site[name].mean(), wins_vs_ridge=int((block[name]<block.OriginalRidge).sum())))
    result = pd.DataFrame(summary)
    result.to_csv(OUT / "scores.csv", index=False)
    # Sample whole dates (all three sites and all 96 steps together).
    # This measures sensitivity to the mix of dates, not uncertainty on future years.
    paired = []
    rng = np.random.default_rng(2453712)
    for phase, block in loss.groupby("phase"):
        scores = block.groupby("date")[LABELS].mean()
        draws = rng.integers(len(scores), size=(10000,len(scores)))
        for name in ("OriginalRidge", "NoHistory", "NoProfile"):
            delta = (scores[name] - scores.Proposed).to_numpy()
            lo, hi = np.quantile(delta[draws].mean(1), [.025, .975])
            paired.append(dict(phase=phase, reference=name, dates=len(delta),
                               wins=int((delta>0).sum()), mean_pp=delta.mean(),
                               q025_pp=lo, q975_pp=hi))
    pd.DataFrame(paired).to_csv(OUT / "paired_dates.csv", index=False)
    by_fold = loss.groupby("train_days")[LABELS].mean()
    by_fold.to_csv(OUT / "folds.csv")
    print(result.round(5).to_string(index=False))
    print(by_fold.round(5).to_string())
    base = result[result.phase == "default"].set_index("model").nMAE
    assert round(base.OriginalRidge,4) == 1.8383 and round(base.SeasonalNaive,4) == 2.4727
    return base


def driver_tests(df, default):
    py = [sys.executable,"-B","run.py"]
    output = subprocess.check_output(py, cwd=PKG, encoding="utf-8")
    assert output.splitlines() == [f"SeasonalNaive validation nMAE = {default.SeasonalNaive:.4f}%",
                                   f"solution validation nMAE = {default.Proposed:.4f}%"]
    (OUT / "run.txt").write_text(output,encoding="utf-8")
    # Interface-only smoke test: use 36 disjoint public sections with shifted timestamps.
    # No scores are derived from this test. No hidden data are available.
    histories, forecasts = [], []
    for site,d in df.groupby("site"):
        for i in range(12):
            c = d.iloc[768*i:768*(i+1)].copy()
            c["time"] += pd.Timedelta(days=365)
            cid = f"{site}{i:02d}"
            histories.append(c.iloc[:-96].assign(case_id=cid))
            forecasts.append(c.iloc[-96:][KNOWN].assign(case_id=cid))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        pd.concat(histories).to_csv(path / "history.csv", index=False)
        f = pd.concat(forecasts,ignore_index=True)
        f.to_csv(path / "forecast.csv", index=False)
        subprocess.run(py+[tmp,str(path / "out.csv")],cwd=PKG,check=True)
        p = pd.read_csv(path / "out.csv",parse_dates=["time"])
        assert len(p)==36*96 and np.isfinite(p.prediction_mw).all()
        assert p[["case_id","time"]].equals(f[["case_id","time"]])
        assert p.prediction_mw.between(0,f.capacity_mw).all()
    print(output.strip(), "\nOffline interface OK (36 simulated inputs, no blind score).")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    data = validate_source()
    screen(data)
    means = evaluate(data)
    driver_tests(data,means)
