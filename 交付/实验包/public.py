"""Chronological validation of the submitted Q3 module and paired controls."""
from pathlib import Path
import os
for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
import hashlib
import pickle
import subprocess
import sys
import tempfile
import pandas as pd
import numpy as np

from q3 import solution as v2
from experiments import original_ridge, previous_v1

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "q3/train.csv"
OUT = ROOT / "results/q3"
KNOWN = ["site", "time", "capacity_mw", "nwp_ghi", "nwp_temp"]
METHODS = ["SeasonalNaive", "OriginalRidge", "V1", "V2", "NoHistory", "NoVolatility", "NoWithinDay"]
N = 96


def stamp(obj):
    return hashlib.sha256(pickle.dumps(obj, protocol=5)).hexdigest()


def load():
    data = pd.read_csv(DATA, parse_dates=["time"]).sort_values(["site","time"], ignore_index=True)
    assert data.columns[:5].tolist() == KNOWN and len(data) == 3*365*N
    assert set(data.site) == set("ABC") and not data.isna().any().any()
    stamps = pd.date_range("2025-01-01", periods=365*N, freq="15min")
    for _, d in data.groupby("site"):
        assert pd.DatetimeIndex(d.time).equals(stamps)
        assert d.capacity_mw.nunique() == 1 and d.capacity_mw.iloc[0] > 0
    return data


def fit(train, controls=True):
    model = v2.fit(train.copy())
    assert model[1] is not None
    models = dict(V2=model, OriginalRidge=original_ridge.fit(train.copy()), V1=previous_v1.fit(train.copy()))
    if controls:
        state = model[1][0]
        center, spread, mu, cov, trans, pi = state
        hist = [train[c].to_numpy().reshape(-1,N) for c in ("lmd_ghi", "lmd_temp")]
        z = (v2._weather(*hist).reshape(3,-1,3)-center)/spread
        models["mass"] = v2._filter(v2._likelihood(z,mu,cov),trans,pi).mean((0,1))
    return models


def controls(models, h, f):
    """Ablate one operation at a time without changing q3/solution.py."""
    co, (state,bounds,means,cov,betas) = models["V2"]
    center,spread,mu,variance,A,pi = state
    ft = f.nwp_temp.to_numpy()
    u,env,length,err = v2._cloud(f.nwp_ghi.to_numpy()[None],ft[None])
    assert err[0] <= .05
    weather = v2._weather(*[h[c].to_numpy().reshape(7,N) for c in ("lmd_ghi","lmd_temp")])
    likelihood = v2._likelihood((weather-center)/spread,mu,variance)
    prior = v2._filter(likelihood[None],A,pi)[0,-1]@A
    z = v2._logit(u,*bounds)
    desc = v2._describe(z)[0]
    full = v2._likelihood(desc,means,cov)
    level = v2._likelihood(desc[:1],means[:,:1],cov[:,:1,:1])

    def recover(weight, dynamic=True):
        b = betas[weight.argmax()]
        ratio = b[0]+b[1]*z.mean()+b[2]*(z[0]-z.mean())*float(dynamic)
        g = np.maximum(0,1000*ratio*env[0]*(length[0]/48)**1.2)
        return np.clip(v2._power(g,ft)@co[f.site.iloc[0]],0,1)*f.capacity_mw.to_numpy()
    return {"full":recover(prior*full), "NoHistory":recover(models["mass"]*full),
            "NoVolatility":recover(prior*level), "NoWithinDay":recover(prior*full,False)}


def predict(models, h, f):
    assert len(h) == 672 and len(f) == N and list(f.columns) == KNOWN
    assert h.time.iloc[-1]+pd.Timedelta(minutes=15) == f.time.iloc[0]
    assert f.site.nunique()==h.site.nunique()==1 and h.site.iloc[0]==f.site.iloc[0]
    y = dict(SeasonalNaive=h.power_mw.to_numpy()[-N:],
             OriginalRidge=original_ridge.predict(models["OriginalRidge"],h.copy(),f.copy()),
             V1=previous_v1.predict(models["V1"],h.copy(),f.copy()),
             V2=v2.predict(models["V2"],h.copy(),f.copy()))
    if "mass" in models:
        ctrl = controls(models,h,f)
        np.testing.assert_allclose(ctrl.pop("full"),y["V2"],rtol=0,atol=1e-10)
        y.update(ctrl)
    for p in y.values():
        assert p.shape == (N,) and np.isfinite(p).all()
        assert (p>=0).all() and (p<=f.capacity_mw.to_numpy()+1e-10).all()
    return y


def phase(cut,j):
    if cut < 205:
        return "dev"
    if j in (7,15,23,31):
        return "default" if cut==333 else "extra"
    if j in (11,19,27):
        return "reserve"
    return "remaining"


def check_driver():
    def run(where):
        return subprocess.check_output([sys.executable,"-X","utf8","-B","run.py"],
                                       cwd=where,encoding="utf-8").strip()
    s = run(ROOT/"q3")
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for src,dst in [(DATA,"train.csv"),(ROOT/"q3/run.py","run.py"),
                        (ROOT/"experiments/original_ridge.py","solution.py")]:
            (d/dst).write_bytes(src.read_bytes())
        baseline=run(d)
    assert "1.8383%" in baseline and "1.2357%" in s and "2.4727%" in s
    print("Original:\n"+baseline+"\nV2:\n"+s)
    return "Original\n"+baseline+"\nV2\n"+s+"\n"


def main():
    if not __debug__:
        raise ValueError("Run without -O")
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"driver.txt").write_text(check_driver(),encoding="utf-8")
    data = load()
    daily, points = [], []
    for cut in range(77,334,32):
        train = data[data.time < data.time.min()+pd.Timedelta(days=cut)]
        assert len(train)==3*N*cut
        models = fit(train)
        before = stamp(models)
        for site,d in data.groupby("site"):
            for j in range(7,32):
                t=(cut+j)*N
                h=d.iloc[t-7*N:t].copy()
                f=d.iloc[t:t+N][KNOWN].copy()
                assert train.time.max() < h.time.iloc[0]
                predictions=predict(models,h,f)
                actual = d.iloc[t:t+N].power_mw.to_numpy()
                score={name:np.abs(p-actual).mean()/f.capacity_mw.iloc[0]*100
                       for name,p in predictions.items()}
                label=dict(phase=phase(cut,j),cut=cut,site=site,date=str(f.time.iloc[0].date()))
                daily.append({**label,**score})
                points.append(pd.DataFrame(dict(**label,time=f.time.to_numpy(),
                             capacity=f.capacity_mw.to_numpy(),actual_mw=actual,**predictions)))
        assert stamp(models)==before
    daily = pd.DataFrame(daily)
    assert len(daily)==675 and not daily.duplicated(["site","date"]).any()
    assert daily.phase.value_counts().to_dict()==dict(dev=300,default=12,extra=48,reserve=45,remaining=270)
    out=[]
    for split,g in [*daily.groupby("phase",sort=False),("all",daily)]:
        for site,block in [*g.groupby("site"),("ABC",g)]:
            row=block.groupby("site")[METHODS].mean().mean().to_dict()
            out.append(dict(phase=split,site=site,station_days=len(block),**row))
    summary = pd.DataFrame(out)
    for name,table in [("daily",daily),("scores",summary),("points",pd.concat(points,ignore_index=True))]:
        table.to_csv(OUT/(name+".csv"),index=False,float_format="%.12g")
    print(summary[summary.site=="ABC"].round(6).to_string(index=False))


if __name__ == "__main__":
    main()
