"""Q3 v2. Daily weather HMM, calibrated irradiance, site power response.

No filesystem access, external data, test-time fitting across samples, or RNG.
Training data contain equal-length, uninterrupted daily records at each site.
The coupled NWP model is specific to this simulated dataset.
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


def fit(train):
    d = train.sort_values(['site', 'time'])
    co = {}
    for s, block in d.groupby('site', sort=True):
        X = _power(block.lmd_ghi.to_numpy(float), block.lmd_temp.to_numpy(float))
        y = (block.power_mw/block.capacity_mw).to_numpy(float)
        co[s] = np.linalg.lstsq(X, y, rcond=None)[0]
    f, ft, g, t = [d[k].to_numpy(float).reshape(-1, N)
                   for k in ['nwp_ghi', 'nwp_temp', 'lmd_ghi', 'lmd_temp']]
    signal, env, length, rmse = _cloud(f, ft)
    # Fallback for inputs that do not exhibit this dataset's NWP coupling.
    if np.median(rmse) > .05 or np.ptp(signal) < 1e-6:
        return co, None
    state, p = _fit_states(_weather(g, t).reshape(len(co), -1, 3))
    bounds = _bounds(signal, p)
    z = _logit(signal, *bounds)
    F = _describe(z)
    rate = p/np.maximum(p.sum(0), 1e-9)
    centers = rate.T@F
    v = F[:, None, :]-centers
    cov = np.einsum('nk,nki,nkj->kij', rate, v, v) + np.diag([.02, .00045])
    # Keep the solar envelope outside the weather model. Its magnitude is also
    # the observation weight when fitting normalized irradiance.
    base = env*(length[:, None]/48)**1.2
    valid = env > .09
    daily = F[:, 0, None]
    X = np.stack((np.ones_like(z), np.broadcast_to(daily, z.shape), z-daily), axis=-1)[valid]
    y = g[valid]/1000/base[valid]
    betas = np.stack([_regression(X, y, (base*p[:, k, None])[valid]) for k in range(3)])
    return co, (state, bounds, centers, cov, betas)


def predict(models, history, forecast):
    """Return exactly one day in MW. Each call starts from the same trained prior."""
    co, correction = models
    site = forecast.site.iloc[0]
    f, ft = [forecast[k].to_numpy(float) for k in ('nwp_ghi', 'nwp_temp')]
    if f.shape != (N,):
        raise ValueError('Expected exactly 96 forecast rows')
    if not (f > 0).any():
        return np.zeros(N)
    g = f
    if correction is not None:
        state, bounds, centers, cov, betas = correction
        signal, env, length, rmse = _cloud(f[None], ft[None])
        if rmse[0] <= .05:
            hg, ht = [history[k].to_numpy(float).reshape(-1, N) for k in ('lmd_ghi', 'lmd_temp')]
            center, spread, mu, variance, A, pi = state
            e = _likelihood((_weather(hg, ht)-center)/spread, mu, variance)
            prior = _filter(e[None], A, pi)[0, -1]@A
            z = _logit(signal, *bounds)
            likelihood = _likelihood(_describe(z)[0], centers, cov)
            beta = betas[np.argmax(likelihood*prior)]
            daily = z.mean()
            ratio = beta[0] + beta[1]*daily + beta[2]*(z[0]-daily)
            g = np.maximum(0, 1000*ratio*env[0]*(length[0]/48)**1.2)
    return np.clip(_power(g, ft)@co[site], 0, 1)*forecast.capacity_mw.to_numpy(float)
