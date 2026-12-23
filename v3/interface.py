"""Check course API parity on development dates. Predict without access to targets."""
from protocol import *
from candidate import solution as v3
from increments import params, contrasts, rsp
import pickle

SELECTED = 'power_shared_temp'
assert Path(v3.__file__).resolve() == DIST / 'solution.py'


def predict_pairs(train, pairs, check_development=False):
    """Use both real course interfaces. The analysis implementation is a cross-check only."""
    p = frozen(train, pairs)
    m = v3.fit(train)
    assert m[1] is not None
    for left, right in zip(p.model[1][0], m[1][0]):
        np.testing.assert_array_equal(left, right)
    before = pickle.dumps(m, protocol=5)
    out2, out3, gh, th, choice = [], [], [], [], []
    for i, (h, f) in enumerate(pairs):
        assert h.shape[0] == 7*N and f.shape == (N, len(KNOWN)) and list(f) == KNOWN
        assert h.site.nunique() == f.site.nunique() == 1 and h.site.iat[0] == f.site.iat[0]
        assert train.time.max() < h.time.min() and h.time.max() < f.time.min()
        cap = f.capacity_mw.to_numpy(float)
        y2 = v2.predict(p.model, h.copy(), f.copy())
        y3 = v3.predict(m, h.copy(), f.copy())
        for y in (y2, y3):
            assert y.shape == (N,) and np.isfinite(y).all()
            assert ((y >= 0) & (y <= cap)).all()
            assert (y[p.x.f[i] == 0] == 0).all()
        g, t, k = v3._correct(m[1], h, p.x.f[i], p.x.ft[i])
        out2.append(y2/cap)
        out3.append(y3/cap)
        gh.append(g)
        th.append(t)
        choice.append(k)

    for (h, f), pred in zip(reversed(pairs), reversed(out3)):
        other = v3.predict(m, h.reset_index(drop=True), f.reset_index(drop=True))
        np.testing.assert_array_equal(pred, other/f.capacity_mw.to_numpy(float))
    assert before == pickle.dumps(m, protocol=5)
    np.testing.assert_array_equal(p.pick, choice)
    np.testing.assert_allclose(p.pred, out2, rtol=0, atol=1e-10)
    stat = dict(cases=len(out2), points=N*len(out2), changed_class=0, order_check=True,
                unchanged_parameters=True, err2=float(np.max(abs(p.pred-out2))))
    if check_development:
        # No alternative methods run on review or new cases.
        g, t = contrasts(params(train, p), p.ghat, p.z, p.q, p.env, p.length, p.x.ft,
                         p.proxy, full=False)['shared_temp']
        co = rsp.fit_power(*arrays(train)[2:], sites(train))
        expected = panel.pow_ratio(np.stack([co[s] for s in p.x.s]), g, t)
        np.testing.assert_allclose(expected, out3, rtol=0, atol=1e-10)
        np.testing.assert_allclose(g, gh, rtol=0, atol=1e-7)
        np.testing.assert_allclose(t, th, rtol=0, atol=1e-8)
        stat['err3'] = float(np.max(abs(expected-out3)))
    bundle = dict(v2=np.stack(out2), v3=np.stack(out3), g2=p.ghat, g3=np.stack(gh),
                  t2=p.x.ft, t3=np.stack(th), env=p.env, chosen=p.pick, q=p.q)
    return bundle, stat


def development():
    check = []
    old = load('power_days').set_index(KEYS)
    for cut, train, pairs, observed, t in prepare('dev'):
        pred, stat = predict_pairs(train, pairs, check_development=True)
        truth = targets(observed)
        expected = old.loc[t.set_index(KEYS).index]
        for key, name in [('v2','v2'), ('v3',SELECTED)]:
            np.testing.assert_allclose(loss(pred[key], truth.y), expected[name], rtol=0, atol=1e-8)
        check.append(dict(cut=cut, **stat))
    return check


if __name__ == '__main__':
    verify_calendars()
    print(save(development(), 'interface_dev').to_string(index=False))
