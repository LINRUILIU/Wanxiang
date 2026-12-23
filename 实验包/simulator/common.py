"""Day matrices and power conversion for the simulator."""
import numpy as np
import pandas as pd
N = 96
KNOWN = ['site', 'time', 'capacity_mw', 'nwp_ghi', 'nwp_temp']
VARS = ['nwp_ghi', 'nwp_temp', 'lmd_ghi', 'lmd_temp', 'power_mw']
def arrays(d):
    """Rows ordered site, day, time. Power is normalized by the site's capacity."""
    values = [d[k].to_numpy(float).reshape(-1,N) for k in VARS]
    values[-1] = values[-1] / d.capacity_mw.to_numpy(float).reshape(-1, N)
    return tuple(values)

def sites(d):
    return d.site.to_numpy()[::N]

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
