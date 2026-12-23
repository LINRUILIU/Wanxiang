"""Q1–Q2. Run the upstream example and compare two additional weather-aware models."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

ROOT = Path(__file__).resolve().parent
PKG = ROOT / "Wanxiang/packages/energy-expert"
STATION = PKG / "dataset/PVOD/station00.csv"
Q1, Q2 = ROOT / "results/q1", ROOT / "results/q2"
sys.path[:0] = [str(PKG), str(PKG / "examples")]
from pvod_split_pipeline import load_station
from eneygyexpert.data import ForecastData
from eneygyexpert.pipeline import train_validation_test
from eneygyexpert.window_models import DirectRidgeWindowModel, ModelCapabilities

DAY = 96
NWP = ("nwp_globalirrad", "nwp_directirrad", "nwp_temperature", "nwp_humidity", "nwp_windspeed")
METHODS = ("SeasonalNaive", "AutoRidge", "DirectRidge", "ExtraTrees")
SEED = 2453712


def official_run():
    Q1.mkdir(exist_ok=True, parents=True)
    args = [sys.executable, "-B", str(PKG / "examples/pvod_models_pipeline.py"),
            str(STATION), "--models", *METHODS[:2], "--h", "96", "--step", "96",
            "--season-length", "96", "--context", "672", "--num-samples", "3",
            "--top-k", "2", "--plot", "--plot-windows", "1", "--plot-context", "96",
            "--plot-seed", "42", "--output", "results/q1"]
    env = dict(os.environ, PYTHONPATH=str(PKG), PYTHONUTF8="1")
    with (Q1 / "run.log").open("w", encoding="utf-8") as log:
        subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print((Q1 / "run.log").read_text(encoding="utf-8"))


class WeatherTrees:
    """Route B fixed estimator. No access to actual weather on a forecast day."""
    alias = "ExtraTrees"
    future_covariate_cols = NWP
    capabilities = ModelCapabilities(uses_future_covariates=True,
        requires_future_covariates_in_history=True, required_future_covariate_cols=NWP)

    def fit_frozen(self, window, freq):
        fitted = WeatherTrees()
        fitted.reg = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=20,
                                         n_jobs=1, random_state=SEED)
        fitted.reg.fit(window.history[list(NWP)], window.history.y)
        return fitted

    def forecast(self, window, freq):
        f = window.future_covariates
        out = f[["unique_id", "ds"]].reset_index(drop=True)
        out[self.alias] = self.reg.predict(f[list(NWP)])
        return out


def weather_run(frame):
    data = ForecastData(frame, "15min", historical_covariate_cols=NWP,
                        future_covariate_cols=NWP,
                        future_covariates=frame[["unique_id", "ds", *NWP]])
    direct = DirectRidgeWindowModel(historical_covariate_cols=(), future_covariate_cols=NWP,
                                    lags=4, context_length=672, alpha=1., lower_bound=0.)
    # Run the two fixed models as a separate pair. Both reach the test stage, as in Q1.
    return train_validation_test(data, [direct, WeatherTrees()], h=DAY, step_size=DAY,
                                 min_train_size=672, seasonality=DAY, top_k=2, metric="mae")


def joined_phase(extra, phase):
    if phase == "validation":
        blocks = [pd.read_csv(Q1 / f"validation_{m}.csv") for m in METHODS[:2]]
        additions = extra.validation
    else:
        base = pd.read_csv(Q1 / "test_comparison_forecasts.csv")
        blocks = [base[base.model == m] for m in METHODS[:2]]
        additions = extra.test_results
    blocks += [additions[m].forecasts for m in METHODS[2:]]
    core = None
    for model, block in zip(METHODS, blocks):
        b = block.copy()
        for key in ("origin", "ds"):
            b[key] = pd.to_datetime(b[key])
        b = b.sort_values(["origin", "lead"]).reset_index(drop=True)
        assert b.model.eq(model).all() and b.ds.is_unique and len(b) == 32 * DAY
        assert b.groupby("origin").size().eq(DAY).all()
        assert ((b.ds - b.origin) == pd.to_timedelta(b.lead * 15, unit="min")).all()
        assert np.isfinite(b[["y", "y_pred"]]).all().all()
        if core is None:
            core = b[["origin", "ds", "lead", "y"]].copy()
        else:
            pd.testing.assert_frame_equal(core[["origin","ds","lead","y"]],
                                          b[["origin","ds","lead","y"]])
        core[model] = b.y_pred
    return core


def difference(f, start):
    # All inputs known at start. The last observed point is start - 1.
    pred = f.nwp_globalirrad.iloc[start:start + DAY].to_numpy()
    prev = f.lmd_totalirrad.iloc[start - DAY:start].to_numpy()
    assert len(pred) == len(prev) == DAY
    return float(np.abs(pred - prev).sum() / max((pred + prev).sum(), 1e-9))


def scores(df):
    for m in METHODS:
        residual = df[m] - df.y
        yield dict(model=m, windows=df.origin.nunique(), points=len(df),
                   mae=residual.abs().mean(), rmse=np.sqrt((residual ** 2).mean()),
                   bias=residual.mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse-q1", action="store_true", help="Use saved official Q1 results")
    args = parser.parse_args()
    if not args.reuse_q1:
        official_run()
    Q2.mkdir(exist_ok=True, parents=True)
    f = load_station(STATION).reset_index(drop=True)
    f["unique_id"] = "PVOD"
    assert len(f) == 15802
    train_n = int(0.60 * len(f))
    test_ix = train_n + int(0.20 * len(f))
    # Match the 17:45 forecast start in the test phase. Fit the threshold on train only.
    starts = range(test_ix % DAY + DAY, train_n - DAY + 1, DAY)
    ref = pd.DataFrame([dict(start=f.ds[i], D=difference(f, i)) for i in starts])
    ref.to_csv(Q2 / "train_disagreement.csv", index=False)
    threshold = float(ref.D.median())
    info = json.loads((Q1 / "selection.json").read_text(encoding="utf-8"))
    extra = weather_run(f)
    assert all(extra.boundaries[k] == pd.Timestamp(v) for k, v in info["boundaries"].items())
    metrics = []
    for phase in ("validation", "test"):
        points = joined_phase(extra, phase)
        for row in scores(points):
            metrics.append(dict(phase=phase, **row))
        if phase == "validation":
            points.to_csv(Q2 / "validation.csv", index=False)
        else:
            test = points
    overall = pd.DataFrame(metrics)
    overall.to_csv(Q2 / "scores.csv", index=False)
    for phase, name in (("validation","validation_scores"), ("test","test_comparison_scores")):
        up = pd.read_csv(Q1 / (name + ".csv")).set_index("model")
        sub = overall.loc[overall.phase == phase].set_index("model")
        for m in METHODS[:2]:
            np.testing.assert_allclose(sub.loc[m, ["mae","rmse"]].to_numpy(float),
                                       up.loc[m, ["mae","rmse"]].to_numpy(float))
    assert test.ds.iloc[0] == f.ds.iloc[test_ix]
    index = f.set_index("ds")
    np.testing.assert_allclose(test.y, index.loc[test.ds, "y"])
    test["prev_power"] = index.loc[test.ds - pd.Timedelta(days=1), "y"].to_numpy()
    np.testing.assert_allclose(test.SeasonalNaive, test.prev_power)
    test["prev_ghi"] = index.loc[test.ds - pd.Timedelta(days=1), "lmd_totalirrad"].to_numpy()
    test["forecast_ghi"] = index.loc[test.ds, "nwp_globalirrad"].to_numpy()
    test["actual_ghi"] = index.loc[test.ds, "lmd_totalirrad"].to_numpy()  # diagnostics only
    starts_test = range(test_ix, test_ix + len(test), DAY)
    test["D"] = np.repeat([difference(f, i) for i in starts_test], DAY)
    test["scene"] = np.where(test.D <= threshold, "low", "high")
    assert set(test.scene) == {"low", "high"}
    test.to_csv(Q2 / "test.csv", index=False)
    per_scene = pd.DataFrame([dict(scene=label, **row) for label, g in test.groupby("scene")
                               for row in scores(g)])
    per_scene.to_csv(Q2 / "scenarios.csv", index=False)
    windows = []
    for origin, block in test.groupby("origin"):
        losses = {m: float((block[m] - block.y).abs().mean()) for m in METHODS}
        windows.append(dict(origin=origin, start=block.ds.min(), end=block.ds.max(),
                            scene=block.scene.iloc[0], D=block.D.iloc[0], **losses,
                            mean_mae=np.mean(list(losses.values()))))
    wins = pd.DataFrame(windows)
    wins.to_csv(Q2 / "windows.csv", index=False)
    worst = wins.loc[wins.mean_mae.idxmax()]
    case = test[test.origin == worst.origin].copy()
    case.to_csv(Q2 / "case.csv", index=False)
    sample = pd.Timestamp(pd.read_csv(Q1 / "plotted_test_windows.csv").origin.iloc[0])
    test.loc[test.origin == sample, ["origin","ds","lead","y",*METHODS[:2]]].to_csv(
        Q1 / "window.csv", index=False)
    meta = dict(n_ref=len(ref), threshold=threshold, worst_origin=str(worst.origin),
                q1_origin=str(sample), NWP=NWP, seed=SEED)
    (Q2 / "settings.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(meta, overall.to_string(index=False), per_scene.to_string(index=False),
          wins.nlargest(3, "mean_mae").to_string(index=False), sep="\n")


if __name__ == "__main__":
    main()
