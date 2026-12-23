"""Shared local data access and fixed forward splits for Q3 experiments."""
import os
from pathlib import Path
import sys
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = '1'
HERE = Path(__file__).resolve().parent
STUDENT = HERE.parent / "Wanxiang_PV_Student"
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)
sys.path[:0] = [str(HERE / ".deps"), str(HERE / ".dl"), str(STUDENT)]
import numpy as np
import pandas as pd

DEV = (77, 109, 141, 173)
CHECK = (205, 237, 269, 301, 333)
N = 96
KNOWN = ['site', 'time', 'capacity_mw', 'nwp_ghi', 'nwp_temp']
VARS = ['nwp_ghi', 'nwp_temp', 'lmd_ghi', 'lmd_temp', 'power_mw']
SEED = 20261222

def load_data(days=205):
    df = pd.read_csv(STUDENT / 'train.csv', parse_dates=['time'])
    return prefix(df, days)

def prefix(df, days):
    out = df.loc[df.time < df.time.min().normalize() + pd.Timedelta(days=days)].copy()
    out = out.sort_values(['site','time'], ignore_index=True)
    assert out.groupby('site').size().eq(days*N).all()
    assert out.groupby('site').time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    return out

def offsets(group):
    return {'dev':range(7,32), 'v1':(7,15,23,31), 'reserve':(11,19,27)}[group]

def cases(df, cut, group):
    for s, site in df.groupby('site', sort=True):
        for j in offsets(group):
            i = cut + j
            h = site.iloc[N*(i-7):N*i].copy()
            actual = site.iloc[N*i:N*(i+1)].copy()
            assert len(h)==N*7 and len(actual)==N
            f = actual[KNOWN].copy()
            yield (cut, s, str(f.time.iloc[0].date())), h, f, actual

def arrays(d):
    """Rows ordered site, day, time. Power is normalized by the site's capacity."""
    values = [d[k].to_numpy(float).reshape(-1,N) for k in VARS]
    values[-1] = values[-1] / d.capacity_mw.to_numpy(float).reshape(-1, N)
    return tuple(values)

def sites(d):
    return d.site.to_numpy()[::N]

def save(data, filename):
    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)
    data.to_csv(OUT / filename, index=False, encoding='utf-8-sig', float_format='%.10g')
    return data

def response(g,t):
    x = g/1000.
    return np.stack((x, x*t, x*x), axis=-1)

def physics_fit(d):
    co = {}
    for s,b in d.groupby('site'):
        _,_,g,t,y = arrays(b)
        co[s] = np.linalg.lstsq(response(g,t).reshape(-1,3), y.ravel(), rcond=None)[0]
    return co

def convert(co, labels, g, t):
    return np.clip(np.einsum('ijk,ik->ij', response(g,t), np.stack([co[s] for s in labels])),0,1)
