"""Reconstruct point predictions and verify all 405 daily scores against the frozen runs."""
from common import *
from review import check
from experiment import inputs_for,offline
from candidate_v2 import solution as v2
import solution as v1
import json

def series():
    check()
    df=load_data()
    rows=[]
    for cut in DEV:
        tr=prefix(df,cut)
        full,x,z=inputs_for(df,cut,'dev')
        pairs=[(h,f) for _,h,f,_ in full]
        a=offline(v1,tr,pairs)
        b=offline(v2,tr,pairs)
        for i,((_,s,dt),h,f,actual) in enumerate(full):
            cap=f.capacity_mw.to_numpy()
            rows.append(pd.DataFrame(dict(phase='dev',cut=cut,site=s,date=dt,time=f.time.values,
                       capacity=cap,observed=actual.power_mw.to_numpy(),v1=a[i]*cap,candidate=b[i]*cap)))
    dev=save(pd.concat(rows,ignore_index=True),'points_dev.csv')
    pts=pd.concat([dev,*[pd.read_csv(OUT/f'points_{k}.csv') for k in ('v1','reserve')]],ignore_index=True)
    idx=['phase','cut','site','date']
    table=pd.read_csv(OUT/'paired_cases.csv').set_index(idx)
    diag=pd.concat([pd.read_csv(OUT/k) for k in ('forecast_diagnostic_dev.csv','diagnostic_v1.csv',
                      'diagnostic_reserve.csv')],ignore_index=True).set_index(idx[1:])
    out={}
    for (phase,cut,s,dt),rec in pts.groupby(idx):
        v=table.loc[(phase,cut,s,dt)]
        z=diag.loc[(cut,s,dt)]
        cap=rec.capacity.iloc[0]
        a,b,c=rec[['observed','v1','candidate']].values.T
        assert len(rec)==96 and rec.time.is_monotonic_increasing
        assert abs(abs(a-b).mean()/cap*100-v.v1)<1.e-7
        assert abs(abs(a-c).mean()/cap*100-v.Main)<1.e-7
        values=np.rint(np.stack([a,b,c])*1000).astype(int).tolist()
        out.setdefault(phase,[]).append([s,dt,int(v.ref),int(v.pred),round(z.feature_level,3),
                     round(z.increment_std,5),round(v.v1,4),round(v.Main,4),int(cap),*values])
    assert len(pts)==405*96
    totals=pd.read_csv(OUT/'primary.csv')
    full={}
    for item in totals.itertuples():
        daily=sorted(out[item.phase],key=lambda r:r[7]-r[6])
        full[item.phase]={'base':round(item.reference,5),'main':round(item.nmae,5),
                         'wins':item.wins,'days':daily}
    print('Verified all',len(pts),'15-minute points on 405 dates by site.')
    return full

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--json',type=Path)
    args=p.parse_args()
    data=series()
    if args.json:
        args.json.write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
