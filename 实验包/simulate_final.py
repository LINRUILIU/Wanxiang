"""Paired final check on new 36-case cohorts. No changes to the frozen forecasting code."""
import argparse
from pathlib import Path
from contextlib import nullcontext
import json
import sys
import tempfile
import subprocess
import hashlib
from zipfile import ZipFile, ZIP_DEFLATED
from public import ROOT, load, fit, predict, stamp, KNOWN, N
import numpy as np
import pandas as pd

sys.path.insert(0, str(ROOT/"simulator"))
from structured import Coupled
from states import SEEDS

PLAN = json.loads((ROOT/"simulation_plan.json").read_text(encoding="utf-8"))
OUT = ROOT / "results/simulation"
METHODS = PLAN["methods"]
SITES = PLAN["station_order"]
WEATHER = ["阴雨", "多云", "晴天"]
DAY = pd.Timedelta(days=1)


def starts(calendar):
    start = pd.Timestamp(PLAN["year"],1,1)
    dates = pd.date_range(start, periods=12, freq="8D" if calendar=="first96" else "MS")
    first = (dates-start).days.to_numpy()
    assert (np.diff(first)>=8).all() and first[-1]+8<=365
    return first


def split(data, labels, calendar):
    """Resample on the same non-leap calendar, with new, chronological 2026 timestamps."""
    anchor=starts(calendar)
    days=(np.arange(3)[:,None]*365 + anchor[None,:]).reshape(-1)
    rows=(days[:,None]*N+np.arange(8*N)[None,:]).ravel()
    current=data.iloc[rows].copy().reset_index(drop=True)
    current.time += 365*DAY
    assert current.time.dt.year.eq(PLAN["year"]).all()
    assert not current.duplicated(["site","time"]).any() and len(current)==36*768
    current.insert(0,"case_id",np.repeat([f"{s}{i:02d}" for s in SITES for i in range(1,13)],768))
    assert (current.site==current.case_id.str[0]).all()
    mask=np.arange(len(current))%768>=672
    history=current.loc[~mask].reset_index(drop=True)
    forecast=current.loc[mask,["case_id",*KNOWN]].reset_index(drop=True)
    truth=current.loc[mask,["case_id","site","time","capacity_mw","lmd_ghi","lmd_temp","power_mw"]].reset_index(drop=True)
    truth["state"]=np.repeat(labels.sim_state.to_numpy()[days+7],N)
    assert len(history)==36*672 and len(forecast)==len(truth)==36*96
    assert set(forecast.columns)==set(KNOWN+["case_id"])
    return history,forecast,truth


def issue(models,history,forecast):
    # No argument contains future observations, labels or any other case's predictions.
    rows=[]
    for i in range(36):
        h=history.iloc[i*672:(i+1)*672]
        f=forecast.iloc[i*N:(i+1)*N]
        cid=f.case_id.iloc[0]
        assert h.case_id.eq(cid).all() and f.case_id.eq(cid).all()
        pred=predict(models,h.drop(columns="case_id"),f[KNOWN])
        rows.append(pd.DataFrame(dict(case_id=cid,time=f.time.to_numpy(),**pred)))
    return pd.concat(rows,ignore_index=True)


def verify_official(history,forecast,expected):
    # Isolate the actual grading entry point. There is no truth file in this process.
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        for name in ["run.py","solution.py","train.csv"]:
            (d/name).write_bytes((ROOT/"q3"/name).read_bytes())
        inputs=d/"cases"
        inputs.mkdir()
        history.to_csv(inputs/"history.csv",index=False)
        forecast.to_csv(inputs/"forecast.csv",index=False)
        subprocess.run([sys.executable,"-X","utf8","-B","run.py","cases","predictions.csv"],
                       cwd=d,check=True)
        p=pd.read_csv(d/"predictions.csv",parse_dates=["time"])
        pd.testing.assert_frame_equal(p[["case_id","time"]],expected[["case_id","time"]])
        err=abs(p.prediction_mw-expected.V2).max()
        assert err<1e-9
        return float(err)


def score(calendar,seed,pred,truth):
    pd.testing.assert_frame_equal(truth[["case_id","time"]],pred[["case_id","time"]])
    assert truth.power_mw.between(0,truth.capacity_mw).all()
    err=abs(pred[METHODS].to_numpy()-truth.power_mw.to_numpy()[:,None])
    err=100*err/truth.capacity_mw.to_numpy()[:,None]
    case=truth.iloc[::N].reset_index(drop=True)
    scores=case[["case_id","site"]].copy()
    scores["calendar"]=calendar
    scores["seed"]=seed
    scores["date"]=case.time.dt.strftime("%Y-%m-%d")
    scores["weather"]=np.asarray(WEATHER)[case.state.to_numpy(int)]
    scores[METHODS]=err.reshape(36,N,len(METHODS)).mean(1)
    assert scores.groupby("site").size().eq(12).all()
    return scores


def profile(frame):
    daytime=frame.lmd_ghi.gt(0)
    return dict(power_pct=100*(frame.power_mw/frame.capacity_mw).mean(),
                daylight_ghi_mae=abs(frame.nwp_ghi-frame.lmd_ghi)[daytime].mean(),
                daylight_temp_mae=abs(frame.nwp_temp-frame.lmd_temp)[daytime].mean(),
                power_zero_share=frame.power_mw.eq(0).mean())


def summarize(daily):
    site=daily.groupby(["calendar","seed","site"])[METHODS].mean().reset_index()
    pooled=site.groupby(["calendar","seed"])[METHODS].mean().reset_index()
    pooled["site"]="ABC"
    combined=pd.concat([site,pooled],ignore_index=True)
    rows=[]
    for (cal,s), block in combined.groupby(["calendar","site"]):
        for m in METHODS:
            v=block[m]
            rows.append(dict(calendar=cal,site=s,method=m,batches=len(v),mean=v.mean(),sd=v.std(),
                        p05=v.quantile(.05),median=v.median(),p95=v.quantile(.95),
                        v2_minus_method_pp=(block.V2-v).mean(),v2_wins=int((block.V2<v).sum())))
    weather=daily.groupby(["calendar","weather"])[METHODS].mean()
    weather.insert(0,"case_count",daily.groupby(["calendar","weather"]).size())
    return combined,pd.DataFrame(rows),weather.reset_index()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--archive",type=Path,help="Optionally keep all generated CSVs outside results.")
    args=parser.parse_args()
    if not __debug__:
        raise ValueError("Run without -O")
    assert tuple(PLAN["hmm_seeds"])==SEEDS and PLAN["days_per_case"]==8
    assert PLAN["training_days"]==365 and PLAN["year"]==2026
    OUT.mkdir(parents=True,exist_ok=True)
    train=load()
    sim=Coupled(train)
    models=fit(train,controls=False)
    original=stamp(models)
    count=PLAN["sequences_per_calendar"]
    all_cases,checks,profiles=[],[],[]
    labels_used=set()
    hashes=set()
    with ZipFile(args.archive,"x",compression=ZIP_DEFLATED,compresslevel=3) if args.archive else nullcontext() as archive:
        if archive:
            archive.write(ROOT/"simulation_plan.json","simulation_plan.json")
            archive.write(ROOT/"versions.json","versions.json")
        for cal,start in PLAN["calendar_seeds"].items():
            ind=(starts(cal)[:,None]*N+np.arange(8*N)[None,:]).ravel()
            matched=train.iloc[(ind[None,:]+np.arange(3)[:,None]*365*N).ravel()]
            profiles.append(dict(calendar=cal,source="public",seed=0,**profile(matched)))
            for k in range(count):
                seed=start+k
                assert seed not in labels_used
                labels_used.add(seed)
                data,labels=sim.generate(seed,mode="markov")
                assert np.isfinite(data.iloc[:,2:].to_numpy()).all()
                assert data.power_mw.between(0,data.capacity_mw).all()
                assert not (data.lmd_ghi.to_numpy()==train.lmd_ghi.to_numpy()).reshape(-1,96).all(1).any()
                raw_hash=hashlib.sha256(data.iloc[:,3:].to_numpy(dtype="<f8").tobytes()).hexdigest()
                assert raw_hash not in hashes
                hashes.add(raw_hash)
                h,f,truth=split(data,labels,cal)
                profiles.append(dict(calendar=cal,source="generated",seed=seed,**profile(data.iloc[matched.index])))
                pred=issue(models,h,f)
                assert stamp(models)==original
                err=None
                if k in (0,count-1):
                    err=verify_official(h,f,pred)
                    # Same case, move it to the first position and repeat it.
                    ix=np.r_[np.arange(35*672,36*672),np.arange(35*672)]
                    iy=np.r_[np.arange(35*N,36*N),np.arange(35*N)]
                    rotated=issue(models,h.iloc[ix],f.iloc[iy])
                    np.testing.assert_array_equal(rotated.V2.to_numpy(),pred.V2.to_numpy()[iy])
                    assert stamp(models)==original
                checks.append(dict(calendar=cal,seed=seed,generated_sha256=raw_hash,
                                   driver_max_abs_diff=err,case_count=36))
                all_cases.append(score(cal,seed,pred,truth))
                if k==0:
                    detail=truth.join(pred[METHODS])
                    detail.to_csv(OUT/f"example_{cal}.csv",index=False,float_format="%.12g")
                if archive:
                    for name,frame in [("cases/history",h),("cases/forecast",f),("score/truth",truth),
                                       ("score/predictions",pred)]:
                        archive.writestr(f"{cal}/{seed}/{name}.csv",
                                         frame.to_csv(index=False,lineterminator="\n",float_format="%.12g"))
                if (k+1)%16==0:
                    print(cal,k+1,"/",count,flush=True)
    daily=pd.concat(all_cases,ignore_index=True)
    batches,summary,weather=summarize(daily)
    assert len(daily)==2*count*36 and len(hashes)==2*count
    for name,frame in [("daily",daily),("batches",batches),("scores",summary),("weather",weather),
                       ("profiles",pd.DataFrame(profiles)),("inputs",pd.DataFrame(checks))]:
        frame.to_csv(OUT/(name+".csv"),index=False,float_format="%.12g")
    print(summary[summary.site.eq("ABC")].round(5).to_string(index=False))


if __name__=="__main__":
    main()
