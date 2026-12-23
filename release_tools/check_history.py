"""Audit public case IDs, baselines, ablations and stored points against the pre-existing study."""
from pathlib import Path
import pandas as pd
import json

ROOT = Path(__file__).resolve().parents[1]
OLD = ROOT/"research/results"


def verify(directory):
    def read(folder,name):
        return pd.read_csv(folder/(name+".csv"))
    keys=["cut","site","date"]
    daily=read(directory,"daily")
    methods=["SeasonalNaive","OriginalRidge","V1","V2","NoHistory","NoVolatility","NoWithinDay"]
    earlier=read(OLD,"paired_cases").rename(columns={"Main":"V2","Yesterday":"SeasonalNaive","v1":"V1"})
    x=daily.merge(earlier[keys+methods],on=keys,validate="1:1")
    assert len(x)==len(earlier)==405
    diff={m:abs(x[m+"_x"]-x[m+"_y"]).max() for m in methods}
    more=read(ROOT/"nmae_floor/results","paired_days")
    assert more.groupby(keys).actual_v2.nunique().eq(1).all()
    y=daily.merge(more.drop_duplicates(keys),on=keys,validate="1:1")
    assert len(y)==len(daily)==675
    dev=abs(y.V2-y.actual_v2).max()
    old=pd.concat([read(OLD,"points_"+phase) for phase in ["dev","v1","reserve"]])
    points=read(directory,"points")
    z=old.merge(points,on=["cut","site","time"],validate="1:1")
    assert len(z)==len(old)==38880 and len(points)==64800
    mx=abs(z.V2-z.candidate).max()
    assert max([mx,dev,*diff.values()])<1e-7
    return dict(checked_seven_methods_on=405,max_diffs_pp=diff,checked_days=675,max_v2_diff_pp=dev,
                checked_previous_point_predictions=38880,max_v2_diff_MW=mx,tolerance=1e-7)


if __name__=="__main__":
    record=verify(ROOT/"tmp/q3_first/results/q3")
    (ROOT/"output/q3_public_verification.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    print(record)
