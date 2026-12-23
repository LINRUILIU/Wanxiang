"""Re-grade stored synthetic inputs with the original run.py in isolated subdirectories."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zipfile import ZipFile
import io
import json
import sys
import os
import tempfile
import subprocess
import hashlib
from public import ROOT
import pandas as pd
import numpy as np


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("Use standard Python without -O")
    parser=argparse.ArgumentParser()
    parser.add_argument("archive",type=Path)
    parser.add_argument("--inputs",type=Path)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--out",type=Path,default=Path("batch_check.csv"))
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    versions=json.loads((ROOT/"versions.json").read_text(encoding="utf-8"))
    source={f:(ROOT/"q3"/f).read_bytes() for f in ("solution.py","run.py")}
    if args.inputs:
        with ZipFile(args.inputs) as inputs:
            source["train.csv"]=inputs.read("q3/train.csv")
    else:
        source["train.csv"]=(ROOT/"q3/train.csv").read_bytes()
    assert digest(source["train.csv"])==versions["inputs"]["q3/train.csv"]
    for key in ("solution","run"):
        assert digest(source[key+".py"])==versions[key]
    saved=pd.read_csv(ROOT/"results/simulation/batches.csv").set_index(["calendar","seed","site"])
    plan=json.loads((ROOT/"simulation_plan.json").read_text(encoding="utf-8"))
    env=dict(os.environ,PYTHONPATH="",PYTHONNOUSERSITE="1",PYTHONUTF8="1")
    with ZipFile(args.archive) as z:
        assert z.read("simulation_plan.json")== (ROOT/"simulation_plan.json").read_bytes()
        assert z.read("versions.json")== (ROOT/"versions.json").read_bytes()
        def verify(item):
            calendar,seed=item
            name=f"{calendar}/{seed}/"
            with tempfile.TemporaryDirectory() as temp:
                folder=Path(temp)
                for fn,content in source.items():
                    (folder/fn).write_bytes(content)
                cases=folder/"cases"
                cases.mkdir()
                for fn in ("history.csv","forecast.csv"):
                    (cases/fn).write_bytes(z.read(name+"cases/"+fn))
                head=pd.read_csv(cases/"forecast.csv")
                assert head.columns.tolist()==["case_id","site","time","capacity_mw","nwp_ghi","nwp_temp"]
                assert len(head)==3456 and head.groupby("case_id").size().eq(96).all()
                subprocess.run([sys.executable,"-B","-X","utf8","run.py","cases","p.csv"],
                               cwd=folder,env=env,check=True)
                produced=pd.read_csv(folder/"p.csv")
            truth=pd.read_csv(io.BytesIO(z.read(name+"score/truth.csv")))
            pred=pd.read_csv(io.BytesIO(z.read(name+"score/predictions.csv")))
            keys=["case_id","time"]
            for df in (truth,pred,head):
                pd.testing.assert_frame_equal(produced[keys],df[keys])
            mae=(produced.prediction_mw-truth.power_mw).abs()/truth.capacity_mw*100
            per_site=mae.groupby(truth.site).mean()
            assert np.isfinite(mae).all() and len(per_site)==3
            point_err=float(abs(produced.prediction_mw-pred.V2).max())
            scores=dict(per_site)
            scores["ABC"]=float(per_site.mean())
            diff=max(abs(value-saved.loc[(calendar,seed,s),"V2"]) for s,value in scores.items())
            assert diff<1e-8 and point_err<1e-8
            return dict(calendar=calendar,seed=seed,rows=len(pred),**scores,
                        max_point_diff_MW=point_err,max_score_diff_pp=diff)
        jobs=[(cal,first+j) for cal,first in plan["calendar_seeds"].items()
              for j in range(plan["sequences_per_calendar"])]
        records=[]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for item in pool.map(verify,jobs):
                records.append(item)
                if len(records)%16==0:
                    print(len(records),"/",len(jobs),flush=True)
    result=pd.DataFrame(records)
    result.to_csv(args.out,index=False)
    print(result.groupby("calendar").ABC.mean())
    print(result[["max_point_diff_MW","max_score_diff_pp"]].max())


if __name__=="__main__":
    main()
