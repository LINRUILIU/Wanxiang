"""Day-ahead PV, v3 candidate. Only NumPy and the supplied DataFrames.

Weather states 0, 1 and 2 are interpreted as 阴雨, 多云 and 晴天.
Use one training prefix and the current case. No fitted data are changed at
prediction time. The three sites have complete, equal-length daily series.
"""

import numpy as np

N = 96
SLOT = np.arange(N)
TEMP_CYCLE = 5 * np.cos(2 * np.pi * (SLOT - 56) / N)
SHAPE = 1.18


def _norm(v):
    return v / np.maximum(v.sum(axis=-1, keepdims=True), 1e-280)


def _likelihood(x, mu, cov):
    """Gaussian emission densities up to a common factor per observation."""
    d = x[..., None, :] - mu
    q = np.einsum('...ij,ijk,...ik->...i', d, np.linalg.inv(cov), d)
    a = -.5 * (q + np.log(np.linalg.det(cov)))
    return np.exp(np.maximum(a - a.max(axis=-1, keepdims=True), -500))


def _filter(e, A, pi):
    a = np.empty_like(e)
    a[:, 0] = _norm(pi * e[:, 0])
    for j in range(1, e.shape[1]):
        a[:, j] = _norm((a[:, j-1] @ A) * e[:, j])
    return a


def _weather(g, t):
    """Daily descriptors from measured history only."""
    n = np.maximum((g > 0).sum(1), 1)
    u = (SLOT - np.argmax(g > 0, axis=1)[:, None] + .5) / n[:, None]
    env = np.sin(np.pi * np.clip(u, 0, 1))**1.2 * (g > 0)
    level = g.sum(1) / (1000 * (n/48.)**1.2 * np.maximum(env.sum(1), 1))
    vg = np.diff(g, 2, axis=1).std(1) / np.maximum(g.mean(1), 1.) * np.sqrt(n/48.)
    vt = np.diff(t, 2, axis=1).std(1)
    return np.column_stack((level, np.log(np.maximum(vg, 1e-6)), np.log(np.maximum(vt, 1e-8))))


def _fit_states(x):
    """Three-state Gaussian HMM with a shared transition matrix.

    Each site is one sequence. EM smoothing is confined to the training prefix.
    Only forward probabilities are used to calibrate the forecast regressions.
    """
    center, spread = x.mean((0, 1)), np.maximum(x.std((0, 1)), 1e-6)
    z = (x - center) / spread
    line = z.reshape(-1, 3)
    mu = np.stack([v.mean(0) for v in np.array_split(line[line[:, 0].argsort()], 3)])
    for _ in range(10):
        label = ((line[:, None] - mu)**2).sum(-1).argmin(1)
        mu = np.array([line[label == j].mean(0) if (label == j).any() else mu[j]
                       for j in range(3)])
    mu = mu[mu[:, 0].argsort()]
    A, pi = .5*np.eye(3) + .5/3, np.ones(3)/3
    cov = np.tile(.25*np.eye(3), (3, 1, 1))
    for _ in range(24):
        e = _likelihood(z, mu, cov)
        a = _filter(e, A, pi)
        b = np.ones_like(a)
        for j in range(z.shape[1]-2, -1, -1):
            b[:, j] = _norm((b[:, j+1]*e[:, j+1]) @ A.T)
        p = _norm(a*b)
        xi = a[:, :-1, :, None]*A*(b[:, 1:]*e[:, 1:])[:, :, None, :]
        xi /= np.maximum(xi.sum((-1, -2), keepdims=True), 1e-280)
        next_A = _norm(xi.sum(1).sum(0) + .2)
        pi = p.mean((0, 1))
        count = np.maximum(p.sum((0, 1)), 1e-8)
        next_mu = np.einsum('ijk,ijh->kh', p, z) / count[:, None]
        v = z[:, :, None] - next_mu
        cov = np.einsum('ijk,ijkm,ijkn->kmn', p, v, v) / count[:, None, None]
        cov += .002*np.eye(3)
        gap = max(np.max(abs(next_A-A)), np.max(abs(next_mu-mu)))
        A, mu = next_A, next_mu
        if gap < 1e-5:
            break
    prob = _filter(_likelihood(z, mu, cov), A, pi).reshape(-1, 3)
    return (center, spread, mu, cov, A, pi), prob


def _cloud(f, t):
    """Fit both daylight boundaries and the shared NWP signal for each day.

    With centered, de-seasonalized NWP temperature r, the fitted relation is
    NWP GHI = sin(pi*u)**1.18 * (a + b*r). Day length, a and b vary by day.
    """
    m = f > 0
    n = m.sum(1)
    j = SLOT - m.argmax(1)[:, None]
    r = t - t.mean(1, keepdims=True) - TEMP_CYCLE
    left = np.full(len(f), .5)
    right = left.copy()
    a = f.sum(1) / np.maximum(n*.60, 1.)
    b = 225*(n/48.)**1.2

    def curve():
        length = np.maximum(n-1+left+right, .01)
        u = np.where(m, (j+left[:, None])/length[:, None], .5)
        w = np.sin(np.pi*u)
        env = m*w**SHAPE
        return length, u, w, env, env*(a[:, None]+b[:, None]*r)

    for _ in range(11):
        length, u, w, env, y = curve()
        d = (np.pi*SHAPE/length)[:, None]*y*np.cos(np.pi*u)/np.maximum(w, 1e-7)
        J = np.stack([d*(1-u), -d*u, env, env*r], axis=2)
        JT = J.transpose(0, 2, 1)
        step = np.linalg.solve(JT@J + 1e-11*np.eye(4), JT@(f-y)[:, :, None])[:, :, 0]
        left = np.clip(left+step[:, 0], 1e-5, 1.)
        right = np.clip(right+step[:, 1], 1e-5, 1.)
        a = np.clip(a+step[:, 2], 1., 1800.)
        b = np.clip(b+step[:, 3], 5., 900.)
        if np.max(abs(step)) < 1e-7:
            break
    length, _, _, env, y = curve()
    rmse = np.sqrt(((y-f)**2).sum(1)/np.maximum(n, 1))
    return r+(a/b)[:, None], env, length, rmse


def _logit(x, low, high):
    p = np.clip((x-low)/(high-low), .0005, .9995)
    return np.log(p)-np.log1p(-p)


def _bounds(x, prob):
    """Learn bounds by stabilizing within-state variability of 15-min increments."""
    p = prob/np.maximum(prob.sum(0), 1e-10)
    lo, hi = x.min(), x.max()
    span = hi-lo

    def criterion(a, b):
        z = _logit(x, a, b)
        sd = np.log(np.maximum(np.diff(z, axis=1).std(1), 1e-8))
        return (p*np.minimum((sd[:, None]-sd@p)**2, .08)).sum()

    a, b = lo-.01*span, hi+.01*span
    gaps = span*np.geomspace(.0002, .04, 25)
    for _ in range(2):
        a = min(lo-gaps, key=lambda v: criterion(v, b))
        b = min(hi+gaps, key=lambda v: criterion(a, v))
    return a, b


def _describe(z):
    return np.column_stack((z.mean(1), np.log(np.maximum(np.diff(z, axis=1).std(1), 1e-6))))


def _regression(X, y, weight):
    """Smoothed absolute error and a final weighted median offset."""
    beta = np.linalg.solve(X.T@(X*weight[:, None])+np.diag([0., .15, .6]), X.T@(y*weight))
    for _ in range(20):
        w = weight/np.sqrt((y-X@beta)**2 + .004**2)
        new = np.linalg.solve(X.T@(X*w[:, None])+np.diag([0., 1., 3.]), X.T@(y*w))
        gap = np.max(abs(new-beta))
        beta = new
        if gap < 1e-6:
            break
    err = y-X@beta
    order = np.argsort(err)
    cdf = np.cumsum(weight[order])
    beta[0] += np.interp(.5, cdf/max(cdf[-1], 1e-12), err[order])
    return beta


def _power(g, t):
    x = g/1000.
    return np.stack([x, x*t, x*x], axis=-1)


def _mean(x, mask):
    return (x * mask).sum(1) / np.maximum(mask.sum(1), 1)


def _sun(length):
    # Local linear expansion of the reference curve's seasonal factor.
    return 1.0 + 1.2 * (length / 48.0 - 1.0)


def _support(clear, valid, prob):
    """Profile a Gaussian increment likelihood including the transform Jacobian."""
    row, tick = np.nonzero(valid[:, 1:] & valid[:, :-1])
    a = clear[row, tick]
    b = clear[row, tick + 1]
    lo, hi = clear[valid].min(), clear[valid].max()
    width = hi - lo
    membership = prob[row]
    counts = membership.sum(0)

    def cost(l, h):
        delta = np.log((b-l)*(h-a) / ((a-l)*(h-b)))
        variance = (delta**2 @ membership) / np.maximum(counts, 1)
        jacobian = np.log((b-l)*(h-b)/(h-l)).sum()
        return .5 * np.log(np.maximum(variance, 1e-15)) @ counts + jacobian

    gaps = width * np.geomspace(.0002, .15, 27)
    lower, upper = lo - .01*width, hi + .01*width
    for _ in range(2):
        lower = min(lo-gaps, key=lambda l: cost(l, upper))
        upper = min(hi+gaps, key=lambda h: cost(lower, h))
    return lower, upper


def _rho(x, valid, prob):
    """Estimate common persistence from 2-hour vs. 15-minute differences."""
    def moment(lag):
        keep = valid[:, lag:] & valid[:, :-lag]
        dx = x[:, lag:] - x[:, :-lag]
        return ((dx**2 * keep).sum(1) @ prob) / np.maximum(keep.sum(1) @ prob, 1e-12)

    ratio = (moment(8) / np.maximum(moment(1), 1e-12)).mean()
    lo, hi = 0., .995
    for _ in range(25):
        rho = (lo + hi) / 2
        if (1 - rho**8) / (1 - rho) < ratio:
            lo = rho
        else:
            hi = rho
    return (lo + hi) / 2


def _day_level(x, rho, keep=None):
    """The endpoints carry extra information for a stationary AR(1) mean."""
    if keep is None:
        return ((1-rho)*x.sum(-1) + rho*(x[..., 0]+x[..., -1])) / ((1-rho)*N + 2*rho)
    day = np.arange(len(x))
    first = x[day, keep.argmax(1)]
    last = x[day, N-1-keep[:, ::-1].argmax(1)]
    return ((1-rho)*(x*keep).sum(1) + rho*(first+last)) / ((1-rho)*keep.sum(1) + 2*rho)


def _fit_bounded(clear, keep, z, prob):
    """Estimate shared day slope and state-dependent within-day slopes.

    Fit one reverse regression from all valid pairs, then convert it into
    forward slopes using variance ratios specific to each weather state.
    """
    low, high = _support(clear, keep, prob)
    p = np.clip((clear-low)/(high-low), 1e-6, 1-1e-6)
    y = np.where(keep, np.log(p)-np.log1p(-p), 0.)
    ry = _rho(y, keep, prob)
    rz = _rho(z, np.ones_like(keep), prob)
    pair = keep[:, 1:] & keep[:, :-1]
    dy, dz = np.diff(y, axis=1), np.diff(z, axis=1)
    vy = (dy**2 * pair).sum(1) @ prob
    vz = (dz**2 * pair).sum(1) @ prob
    reverse = (dy*dz*pair).sum()/max(vy.sum(), 1e-12)
    shape = reverse * vy / np.maximum(vz, 1e-12)

    # Correct for daylight coverage of measured GHI before fitting day levels.
    anchor = _day_level(z, rz)
    observed = _day_level(y, ry, keep)
    offset = _day_level(z, ry, keep) - anchor
    adjusted = observed[:, None] - offset[:, None]*shape
    count = np.maximum(prob.sum(0), 1e-12)
    mx, my = anchor @ prob / count, (adjusted*prob).sum(0) / count
    dx, dy = anchor[:, None]-mx, adjusted-my
    slope = (dx*dy*prob).sum(0).sum() / max((dx**2*prob).sum(0).sum(), 1e-12)
    return low, high, rz, my-slope*mx, slope, shape


def _fit_temperature(t, ft, clear, signal, length, keep, prob):
    """Estimate daily thermal background separately from daytime cloud effects."""
    thermal = t - TEMP_CYCLE
    x = clear - _mean(clear, keep)[:, None]
    y = thermal - _mean(thermal, keep)[:, None]
    beta = (x*y*keep).sum() / max((x*x*keep).sum(), 1e-12)
    target = _mean(thermal - beta*clear, keep)
    X = np.column_stack((prob, length-48, (ft-signal).mean(1)))
    theta = np.linalg.lstsq(X, target, rcond=None)[0]
    return beta, theta


def _fit_station_power(g, t, ratio, site):
    """Remove daily gain variation when estimating common response coefficients.

    Fit within each day first. Only the mean station gain survives training.
    """
    x = g / 1000.
    valid = x > .01
    X = np.stack((t-25, x), axis=-1)
    center = (X*valid[..., None]).sum(1) / np.maximum(valid.sum(1)[:, None], 1)
    design = (X-center[:, None, :])[valid]
    normalized = ratio / np.maximum(.01, x)
    mu = _mean(normalized, valid)
    b = np.zeros(2)
    for _ in range(4):
        level = mu / (1 + center @ b)
        target = (normalized-mu[:, None])/np.maximum(1e-8, level[:, None])
        b = np.linalg.lstsq(design, target[valid], rcond=None)[0]
    gain = mu / (1 + center @ b)
    unit = np.array([1-25*b[0], b[0], b[1]])
    return {s: np.mean(gain[site == s])*unit for s in np.unique(site)}


def fit(train):
    """Fit the weather chain, two irradiance responses and power response once."""
    d = train.sort_values(['site', 'time'])
    names = d.site.to_numpy()[::N]
    f, ft, g, t = [d[k].to_numpy(float).reshape(-1, N)
                   for k in ['nwp_ghi', 'nwp_temp', 'lmd_ghi', 'lmd_temp']]
    y = (d.power_mw/d.capacity_mw).to_numpy(float).reshape(-1, N)
    power = _fit_station_power(g, t, y, names)
    signal, env, length, rmse = _cloud(f, ft)
    if np.median(rmse) > .05 or np.ptp(signal) < 1e-6:
        return power, None
    state, prob = _fit_states(_weather(g, t).reshape(len(power), -1, 3))
    bounds = _bounds(signal, prob)
    z = _logit(signal, *bounds)
    F = _describe(z)
    rate = prob / np.maximum(prob.sum(0), 1e-9)
    centers = rate.T @ F
    v = F[:, None, :] - centers
    cov = np.einsum('nk,nki,nkj->kij', rate, v, v) + np.diag([.02, .00045])

    # Keep the v2 robust fits as one half of the irradiance estimate.
    base = env*(length[:, None]/48)**1.2
    valid = env > .09
    daily = F[:, 0, None]
    X = np.stack((np.ones_like(z), np.broadcast_to(daily, z.shape), z-daily), axis=-1)[valid]
    target = g[valid] / 1000 / base[valid]
    betas = np.stack([_regression(X, target, (base*prob[:, k, None])[valid]) for k in range(3)])

    keep = env > .04
    clear = g / np.maximum(1e-7, 1000*env*_sun(length)[:, None])
    bounded = _fit_bounded(clear, keep, z, prob)
    temperature = _fit_temperature(t, ft, clear, signal, length, keep, prob)
    return power, (state, bounds, centers, cov, betas, bounded, temperature)


def _correct(model, history, f, ft):
    """Use only seven preceding measured days and today's two forecast fields."""
    state, bounds, centers, cov, betas, bounded, temperature = model
    signal, env, length, rmse = _cloud(f[None], ft[None])
    if rmse[0] > .05:
        return f, ft, -1
    hg, ht = [history[k].to_numpy(float).reshape(-1, N) for k in ['lmd_ghi', 'lmd_temp']]
    center, spread, mu, variance, A, pi = state
    e = _likelihood((_weather(hg, ht)-center)/spread, mu, variance)
    prior = _filter(e[None], A, pi)[0, -1] @ A
    z = _logit(signal, *bounds)
    likelihood = _likelihood(_describe(z)[0], centers, cov)
    k = int(np.argmax(likelihood*prior))

    beta = betas[k]
    daily = z.mean()
    linear = beta[0] + beta[1]*daily + beta[2]*(z[0]-daily)
    first = np.maximum(0, 1000*linear*env[0]*(length[0]/48)**1.2)

    lo, hi, rho, intercept, slope, shape = bounded
    level = _day_level(z[0], rho)
    latent = intercept[k] + slope*level + shape[k]*(z[0]-level)
    clear = lo + (hi-lo) / (1+np.exp(-np.clip(latent, -30, 30)))
    sun = 1000*env[0]*_sun(length[0])
    g = .5 * (first + sun*clear)

    thermal_slope, theta = temperature
    background = (ft-signal[0]).mean()
    t0 = theta[k] + theta[-2]*(length[0]-48) + theta[-1]*background
    t = t0 + TEMP_CYCLE + thermal_slope*g/np.maximum(1e-7, sun)
    return g, t, k


def predict(models, history, forecast):
    """Return one fixed 96-point day-ahead forecast in MW."""
    power, model = models
    site = forecast.site.iloc[0]
    f, ft = [forecast[k].to_numpy(float) for k in ['nwp_ghi', 'nwp_temp']]
    if f.shape != (N,) or ft.shape != (N,):
        raise ValueError('Expected exactly 96 forecast rows')
    if not (f > 0).any():
        return np.zeros(N)
    g, temp = f, ft
    if model is not None:
        g, temp, _ = _correct(model, history, f, ft)
    return np.clip(_power(g, temp) @ power[site], 0, 1)*forecast.capacity_mw.to_numpy(float)
