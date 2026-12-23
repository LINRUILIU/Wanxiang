"""Day-ahead solar power. Only NumPy and pandas are needed offline.

Use one pooled library of past days and a site-specific power response.
All arrays in the model are read-only during prediction. GHI in W/m², T in °C.
"""
import numpy as np

DAY = 96
GRID = (np.arange(64) + 0.5) / 64
K, SHARE, SHAPE, EXPONENT = 48, 0.8, 0.5, 0.5
WEIGHTS = (1.0, 0.5, 0.6, 0.0)  # forecast level, roughness, prior level, prior roughness


def intensity(ghi, exponent=EXPONENT):
    """Daily radiation corrected for the length of the positive-irradiance period."""
    n = np.maximum(np.count_nonzero(ghi > 0, axis=-1), 1)
    return ghi.sum(axis=-1) / n**2 / (n / 48.)**exponent


def roughness(ghi):
    return np.std(np.diff(ghi, n=2, axis=-1), axis=-1) / np.maximum(ghi.mean(axis=-1), 1.)


def descriptors(ghi, prev, exponent=EXPONENT):
    return np.stack((intensity(ghi, exponent), roughness(ghi),
                     intensity(prev, exponent), roughness(prev)), axis=-1)


def response(ghi, temp):
    x = ghi / 1000.
    return np.stack((x, x * temp, x * x), axis=-1)


def _profile(ghi, measured, exponent):
    mask = ghi > 0
    n = int(mask.sum())
    if not n:
        return np.zeros_like(GRID)
    return np.interp(GRID, (np.arange(n) + .5) / n, measured[mask]) / (n * (n / 48.)**exponent)


def fit_variant(train, exponent=EXPONENT):
    records, targets, profiles = [], [], []
    coefficients = {}
    for site, df in train.groupby("site", sort=True):
        d = df.sort_values("time")
        dates = d.time.dt.normalize()
        d = d.loc[dates.groupby(dates).transform("size") == DAY]
        if len(d) < 2 * DAY:
            raise ValueError("Need at least two full days per site")
        ghi = d.lmd_ghi.to_numpy(float)
        temp = d.lmd_temp.to_numpy(float)
        y = (d.power_mw / d.capacity_mw).to_numpy(float)
        coefficients[site] = np.linalg.lstsq(response(ghi, temp), y, rcond=None)[0]
        obs = ghi.reshape(-1, DAY)
        nwp = d.nwp_ghi.to_numpy(float).reshape(-1, DAY)
        dates = d.time.to_numpy()[::DAY].astype("datetime64[D]")
        adjacent = np.diff(dates) == np.timedelta64(1, "D")
        records.append(descriptors(nwp[1:], obs[:-1], exponent)[adjacent])
        targets.append(intensity(obs[1:], exponent)[adjacent])
        for g, h in zip(nwp[1:][adjacent], obs[1:][adjacent]):
            profiles.append(_profile(g, h, exponent))
    X, Y = np.concatenate(records), np.concatenate(targets)
    if not len(X):
        raise ValueError("No pairs of consecutive training days")
    return coefficients, X, Y, np.array(profiles), np.maximum(X.std(0), 1e-9), exponent


def fit(train):
    return fit_variant(train)


def predict_variant(models, history, forecast, *, weights=WEIGHTS, k=K,
                    share=SHARE, shape=SHAPE):
    """Same interface plus controls for the comparison and ablations."""
    coef, X, Y, profiles, scale, exponent = models
    ghi = forecast.nwp_ghi.to_numpy(float)
    temp = forecast.nwp_temp.to_numpy(float)
    if ghi.shape != (DAY,):
        raise ValueError("A forecast must contain 96 time steps")
    mask = ghi > 0
    n = int(mask.sum())
    if not n:
        return np.zeros(DAY)
    if share:
        prev = history.lmd_ghi.to_numpy(float)[-DAY:] if any(weights[2:]) else np.zeros(DAY)
        query = descriptors(ghi, prev, exponent)
        delta = (X - query) / scale * weights
        idx = np.argsort(np.sum(delta * delta, axis=1), kind="stable")[:k]
        # A scalar adjustment preserves the entire forecast's intraday pattern.
        adjusted = ghi * (np.median(Y[idx]) / max(float(query[0]), 1e-9))
        if shape:
            # Align neighbor curves by relative daylight time before the median.
            curve = np.median(profiles[idx], axis=0)
            mapped = np.zeros(DAY)
            mapped[mask] = np.interp((np.arange(n) + .5) / n, GRID, curve)
            mapped *= n * (n / 48.)**exponent
            adjusted = (1. - shape) * adjusted + shape * mapped
        ghi = (1. - share) * ghi + share * adjusted
    ratio = response(ghi, temp) @ coef[forecast.site.iloc[0]]
    return np.clip(ratio, 0., 1.) * forecast.capacity_mw.to_numpy(float)


def predict(models, history, forecast):
    """Return a vector of 96 MW values without updating any fitted state."""
    return predict_variant(models, history, forecast)
