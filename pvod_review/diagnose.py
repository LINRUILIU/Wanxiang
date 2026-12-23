"""Window-level audit. Preserve all baseline forecasts and the original test split."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"
sys.path.insert(0, str(ROOT))
import pvod
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

DAY, SEED = pvod.DAY, pvod.SEED
SN, AR, DR, ET = pvod.METHODS
DAYS = (1, 2, 7)
BASE = "et_matched"
VARIANTS = [f"et_mean{k}" for k in DAYS]
CLOCK = "et_slot"
WITH_CLOCK = [f"et_slot_mean{k}" for k in DAYS]


def distances(frame, starts):
    t = np.asarray(starts)[:, None] + np.arange(DAY)
    actual = frame.lmd_totalirrad.to_numpy()
    previous = actual[t - DAY]
    forecast = frame.nwp_globalirrad.to_numpy()[t]
    assert np.isfinite([actual[t], previous, forecast]).all()
    assert min(actual.min(), forecast.min()) >= 0

    def distance(x, y):
        return np.abs(x - y).sum(axis=1) / np.maximum((x + y).sum(axis=1), 1.e-9)

    # Only D is available before the window. A and E are retrospective diagnostics.
    return pd.DataFrame(dict(D=distance(forecast, previous),
                             A=distance(actual[t], previous),
                             E=distance(forecast, actual[t])))


def ridge_check(y, i, idx, pred):
    """Recover the no-intercept Ridge weight from the pre-origin fit sample only."""
    config = json.loads((pvod.Q1 / "selection.json").read_text(encoding="utf-8"))
    selected = config["tuning_logs"][AR][0]["best_config"]
    assert not selected["model_params"]["fit_intercept"]
    assert selected["mlf_init_params"]["lags"] == [DAY]
    alpha = selected["model_params"]["alpha"]
    dy = np.diff(y[:i])
    z = dy[DAY:] - dy[:-DAY]
    z = (z - z.mean()) / z.std()
    x = z[:-DAY]
    beta = x @ z[DAY:] / (x @ x + alpha)
    origins = idx[::DAY] - 1
    # Check all boundaries that would otherwise contribute an offset.
    assert np.all(y[origins[:, None] - DAY * np.arange(3)] == 0)
    prev, older = y[idx - DAY], y[idx - 2 * DAY]
    reconstructed = (1 + beta) * prev - beta * older
    error = np.max(np.abs(reconstructed - pred[AR]))
    assert error < 1e-10
    return dict(previous_weight=1 + beta, older_weight=-beta, max_abs_diff=error,
                direct4_all_zero=int((y[origins[:, None] - np.arange(4)] == 0).all(axis=1).sum()),
                origins=len(origins), fit_n=i)


def history_ablation(frame, i, idx, pred):
    """Fixed estimator, NWP and rows. One extra same-time power feature per treatment."""
    f = frame[list(pvod.NWP)]
    target = frame.y.to_numpy()
    assert np.all(idx - DAY <= np.repeat(idx[::DAY] - 1, DAY))
    assert idx.min() >= max(DAYS) * DAY

    def fit(x, cut):
        reg = ExtraTreesRegressor(n_estimators=128, min_samples_leaf=20,
                                  n_jobs=1, random_state=SEED)
        reg.fit(x.iloc[cut:i], target[cut:i])
        return reg.predict(x.iloc[idx])

    # First check that vectorizing the frozen rolling forecasts matches the pipeline.
    if ET in pred:
        np.testing.assert_allclose(fit(f, 0), pred[ET], rtol=0, atol=1e-12)
    cut = max(DAYS) * DAY
    pred[BASE] = fit(f, cut)
    # Control for the daily cycle before attributing a gain to recent observations.
    clock = f.assign(slot=frame.ds.dt.hour * 4 + frame.ds.dt.minute // 15)
    pred[CLOCK] = fit(clock, cut)
    for name, slot_name, k in zip(VARIANTS, WITH_CLOCK, DAYS):
        avg = sum(frame.y.shift(DAY * lag) for lag in range(1, k + 1)) / k
        pred[name] = fit(f.assign(same_time=avg), cut)
        pred[slot_name] = fit(clock.assign(same_time=avg), cut)


def paired(rows, group, mask, candidate, reference, boot):
    """Signed MAE change per 96-point window, on paired circular 3-window blocks."""
    diff = (rows[candidate] - rows[reference]).to_numpy()
    v = diff[mask]
    n = mask[boot].sum(axis=1)
    samples = (mask * diff)[boot].sum(axis=1)[n > 0] / n[n > 0]
    lo, hi = np.quantile(samples, [.025, .975])
    return dict(group=group, candidate=candidate, reference=reference, n=len(v),
                wins=int((v < -1e-12).sum()), ties=int((np.abs(v) <= 1e-12).sum()),
                delta=v.mean(), median=np.median(v), block_p025=lo, block_p975=hi,
                leave_one_out_min=(v.sum() - v.max()) / (len(v) - 1),
                leave_one_out_max=(v.sum() - v.min()) / (len(v) - 1))


def training_sanity(frame, end):
    """Three earlier, disjoint fortnights. Same time of day, no hyperparameter search."""
    rows = []
    for fold in range(3):
        first = end - (3 - fold) * 14 * DAY
        idx = first + np.arange(14 * DAY)
        pred = pd.DataFrame(index=np.arange(len(idx)))
        history_ablation(frame, first, idx, pred)
        errors = pred.sub(frame.y.to_numpy()[idx], axis=0).abs()
        daily = errors.groupby(np.arange(len(idx)) // DAY).mean()
        for name in [BASE, CLOCK, *WITH_CLOCK]:
            rows.append(dict(start=frame.ds.iloc[first], end=frame.ds.iloc[idx[-1]],
                             fit_rows=first - max(DAYS)*DAY, model=name, windows=len(daily),
                             mae=daily[name].mean(), wins_vs_slot=int((daily[name]<daily[CLOCK]).sum())))
    pd.DataFrame(rows).to_csv(OUT / "training_sanity.csv", index=False)


def sensitivity(daily):
    """Only a sensitivity calculation. The official scores retain every origin."""
    rows = []
    for phase, block in daily.groupby("phase", sort=False):
        hit = block.zero_with_ghi > 0
        after = hit.shift(1, fill_value=False)
        for name, data in [("all", block), ("without_hit_and_following", block[~(hit | after)])]:
            scores = data[[*pvod.METHODS, BASE, CLOCK, *WITH_CLOCK]].mean().to_dict()
            rows.append(dict(phase=phase, subset=name, windows=len(data), **scores))
    pd.DataFrame(rows).to_csv(OUT / "sensitivity.csv", index=False)


def audit(frame, phase, i, thresholds, checks):
    saved = pd.read_csv(pvod.Q2 / f"{phase}.csv", parse_dates=["origin", "ds"])
    n = saved.origin.nunique()
    assert n == 32 and len(saved) == n * DAY
    idx = np.arange(i, i + len(saved))
    assert (frame.ds.to_numpy()[idx] == saved.ds.to_numpy()).all()
    assert (saved.ds - saved.origin == pd.to_timedelta(15 * saved.lead, unit="min")).all()
    np.testing.assert_array_equal(saved.lead, np.tile(np.arange(1, DAY + 1), n))
    y = frame.y.to_numpy()
    np.testing.assert_allclose(y[idx], saved.y)
    np.testing.assert_allclose(y[idx - DAY], saved[SN])
    pred = saved[list(pvod.METHODS)].copy()
    checks[phase] = ridge_check(y, i, idx, pred)
    history_ablation(frame, i, idx, pred)
    daily = distances(frame, idx[::DAY])
    daily.insert(0, "start", saved.ds.iloc[::DAY].to_numpy())
    daily.insert(0, "phase", phase)
    # Post-hoc check only. No observation tags are used during training or forecasting.
    ghi = frame.lmd_totalirrad.to_numpy()[idx]
    conflict = (ghi >= checks["positive_ghi_median"]) & (y[idx] == 0)
    daily["zero_with_ghi"] = conflict.reshape(n, DAY).sum(axis=1)
    daily["window_mean_power"] = y[idx].reshape(n, DAY).mean(axis=1)
    daily["window_mean_ghi"] = ghi.reshape(n, DAY).mean(axis=1)
    selected = frame.iloc[idx[conflict]][["ds", "y", "lmd_totalirrad", "nwp_globalirrad"]]
    selected = selected.assign(phase=phase)
    for name, cut in thresholds.items():
        daily[name + "_high"] = daily[name] > cut
    if phase == "test":
        np.testing.assert_allclose(np.repeat(daily.D, DAY), saved.D)
        np.testing.assert_array_equal(np.repeat(daily.D_high, DAY), saved.scene.eq("high"))
    errors = pred.sub(saved.y, axis=0)
    for name in errors:
        daily[name] = errors[name].abs().to_numpy().reshape(n, DAY).mean(axis=1)
    rng = np.random.default_rng(SEED)
    b = rng.integers(0, n, (20000, (n+2)//3))
    boot = ((b[:, :, None] + np.arange(3)) % n).reshape(len(b), -1)[:, :n]
    groups = {"all": np.ones(n, bool)}
    for key in ("D", "A", "E"):
        high = daily[key + "_high"].to_numpy()
        groups[key + "_low"] = ~high
        groups[key + "_high"] = high
    scores, pairs = [], []
    for group, mask in groups.items():
        res = errors.loc[np.repeat(mask, DAY)]
        for name in errors:
            scores.append(dict(phase=phase, group=group, method=name, n=int(mask.sum()),
                               mae=res[name].abs().mean(), rmse=np.sqrt(res[name].pow(2).mean()),
                               bias=res[name].mean()))
        contrasts = [(AR, SN), (ET, SN), (ET, AR), (CLOCK, BASE)]
        contrasts += [(v, BASE) for v in VARIANTS] + [(v, CLOCK) for v in WITH_CLOCK]
        for a, b in contrasts:
            pairs.append(dict(phase=phase, **paired(daily, group, mask, a, b, boot)))
    return daily, pd.DataFrame(scores), pd.DataFrame(pairs), selected


def main():
    if not __debug__:
        raise ValueError("Run without -O to enable verification.")
    OUT.mkdir(exist_ok=True)
    frame = pvod.load_station(pvod.STATION).reset_index(drop=True)
    train = int(len(frame) * .6)
    test = train + int(len(frame) * .2)
    ref = distances(frame, range(test % DAY + DAY, train - DAY + 1, DAY))
    thresholds = ref.median().to_dict()
    settings = json.loads((pvod.Q2 / "settings.json").read_text(encoding="utf-8"))
    assert thresholds["D"] == settings["threshold"] and len(ref) == settings["n_ref"]
    checks = dict(thresholds=thresholds, ref_windows=len(ref), matched_start=max(DAYS)*DAY)
    ghi = frame.lmd_totalirrad.iloc[:train]
    checks["positive_ghi_median"] = float(ghi[ghi > 0].median())
    results = [audit(frame, phase, i, thresholds, checks)
               for phase, i in [("validation", train), ("test", test)]]
    for name, parts in zip(["windows", "scores", "paired", "zero_power"], zip(*results)):
        content = pd.concat(parts, ignore_index=True)
        content.to_csv(OUT / f"{name}.csv", index=False)
        if name == "windows":
            sensitivity(content)
        if name == "paired":
            print(content.loc[content.group == "all"].round(5).to_string(index=False))
    training_sanity(frame, train - (train - test) % DAY)
    (OUT / "checks.json").write_text(json.dumps(checks, indent=2), encoding="utf-8")
    print(checks)


if __name__ == "__main__":
    main()
