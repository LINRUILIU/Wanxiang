"""Deterministic matching certificates for nMAE. No weather model, no simulated data."""
from pathlib import Path
import argparse, hashlib, json
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
CSV=ROOT/'Wanxiang_PV_Student/train.csv'
OUT=HERE/'results'
N=96
SITES=['A','B','C']
COLUMNS=['nwp_ghi','nwp_temp','lmd_ghi','lmd_temp','power_mw']


def read():
    data=pd.read_csv(CSV,parse_dates=['time']).sort_values(['site','time'],ignore_index=True)
    assert data.shape==(3*365*N,8) and not data.isna().values.any()
    assert data.site.drop_duplicates().tolist()==SITES
    assert data.groupby('site').capacity_mw.nunique().max()==1
    assert data.groupby('site').time.diff().dropna().eq(pd.Timedelta(minutes=15)).all()
    raw=data[COLUMNS].to_numpy(float).reshape(3,365,N,5)
    norm=raw.copy()
    norm[...,4]/=data.capacity_mw.to_numpy().reshape(3,365,N)
    return raw,norm


def calendar():
    # Build the public 675 cases directly. No previously computed predictions needed.
    cuts=np.arange(77,334,32)
    day=cuts[:,None]+np.arange(7,32)
    return day.ravel()


def digits(a):
    return len({np.ascontiguousarray(row).tobytes() for row in a})


def duplicates(raw):
    f=raw[:,7:,:,:2].reshape(-1,192)
    all_x=np.stack([np.r_[raw[s,i-7:i].ravel(),raw[s,i,:,:2].ravel()]
                    for s in range(3) for i in range(7,365)])
    assert all_x.shape==(1074,3552)
    return dict(complete_days=len(f),distinct_forecasts=digits(f),distinct_full_series=digits(all_x),
                input_coordinates_without_metadata=all_x.shape[1],station_days_within_rolling=3*len(calendar()),
                train_sha256=hashlib.sha256(CSV.read_bytes()).hexdigest())


def rms(a,scale):
    x=(a/scale).reshape(len(a),-1)
    return cdist(x,x)/np.sqrt(x.shape[1])


def groups(days,dist):
    # Each column is a permutation. Every day has the same weight, including odd group sizes.
    pos=np.arange(len(days))
    slots=[pos]
    for j in range(3):
        valid=np.ones_like(dist,bool)
        for old in slots:
            valid &= abs(days[old,None]-days[None,:])>=8
        a,b=linear_sum_assignment(np.where(valid,dist,np.inf))
        assert np.array_equal(a,pos) and valid[a,b].all()
        slots.append(b)
    result=np.column_stack(slots)
    assert np.all(np.sort(result,axis=0)==pos[:,None])
    assert (np.diff(np.sort(days[result],axis=1),axis=1)>=8).all()
    return result


def make_groups(raw,s,days,mode):
    # Standardize using the fixed initial training period; only input columns enter distances.
    # Within a residue class the 8-day windows are disjoint. No scored day is a
    # history row for another case used by the same assignment.
    f=raw[s,days,:,:2]
    sd=raw[:,:77].std(axis=(0,1,2))
    df=rms(f,sd[:2])
    if mode=='F':
        idx=groups(days,df)
    else:
        idx=np.empty((len(days),4),int)
        for r in range(8):
            ii=np.flatnonzero(days%8==r)
            block=days[ii]
            d=df[np.ix_(ii,ii)]
            if mode=='FH8':
                # Compute these scales without any scored power values from the block.
                use=np.setdiff1d(np.arange(77),block)
                scl=raw[:,use].std(axis=(0,1,2))
                history=block[:,None]-np.arange(1,8)
                assert not np.intersect1d(history,block).size
                d=np.hypot(d,rms(raw[s,history],scl))
            else:assert mode=='F8'
            idx[ii]=ii[groups(block,d)]
    assert np.all(np.sort(idx,axis=0)==np.arange(len(days))[:,None])
    return days[idx]


def scatter(a):
    # a = (centers, group members, 96); absolute errors in % of capacity.
    return np.abs(a-np.median(a,axis=1,keepdims=True)).mean((1,2))


def study(raw,study_name,day_indices,reference=None):
    results=[];pairs=[]
    for mode in ['F','F8','FH8']:
        by_site=[make_groups(raw,s,ix,mode) for s,ix in enumerate(day_indices)]
        for k in [2,4]:
            ys=[];fs=[];actual=[]
            for s,m in enumerate(by_site):
                ix=m[:,:k]
                y=100*raw[s,ix, :,4]
                # No power from a target day is used before assignment.
                ys.extend(scatter(y))
                if k==2:
                    np.testing.assert_allclose(scatter(y),np.abs(y[:,0]-y[:,1]).mean(1)/2)
                if reference is not None:
                    p=reference[s,ix,:]
                    assert np.isfinite(p).all()
                    fs.extend(scatter(p))
                    actual.extend(abs(y[:,0]-p[:,0]).mean(1))
                    np.testing.assert_allclose(abs(y-p).mean(),abs(y[:,0]-p[:,0]).mean(),atol=1e-12)
                if k==4:
                    for a,b,c,d in m:
                        pairs.append(dict(sample=study_name,metric=mode,site=SITES[s],day=a+1,near1=b+1,
                                           near2=c+1,near3=d+1))
            vy=np.mean(ys)
            row=dict(sample=study_name,metric=mode,members=k,n=len(ys),truth_spread=vy)
            for b in [0,0.5,1,1.5,2,2.5,3]:
                row[f'bound_budget_{b:g}']=max(0.,vy-b)
            if reference is not None:
                vf=np.mean(fs)
                real=np.mean(actual)
                assert vy<=vf+real+1.e-10
                row.update(v2_spread=vf,bound_at_v2_budget=max(0.,vy-vf),score=real)
            results.append(row)
    return pd.DataFrame(results),pd.DataFrame(pairs)


def reference_only():
    folder=ROOT/'v3/results/assessment'
    archive=folder/'forecasts.npz'
    expected=json.loads((folder/'forecast_record.json').read_text(encoding='utf-8'))['traces_sha256']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==expected
    cal=calendar()
    value=np.full((3,365,96),np.nan)
    clouds=[]
    with np.load(archive,allow_pickle=False) as z:
        site=z['keys'][:,1]
        dates=pd.to_datetime(z['keys'][:,2]).dayofyear.to_numpy()-1
        for j,s in enumerate(SITES):
            mask=site==s
            assert np.array_equal(np.sort(dates[mask]),cal)
            value[j,dates[mask]]=100*z['v2'][mask]
            clouds.append(np.sort(dates[mask&(z['chosen']==1)]))
    return value,clouds


def save(data,name):
    data.to_csv(OUT/(name+'.csv'),index=False,float_format='%.12g',encoding='utf-8-sig')


def main(data_only=False):
    OUT.mkdir(exist_ok=True)
    raw,d=read()
    meta=duplicates(raw)
    print(meta)
    (OUT/'duplicates.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    full,ids1=study(d,'all_legal',[np.arange(7,365)]*3)
    rolls,ids2=study(d,'rolling',[calendar()]*3)
    # The following three artifacts are computed using the student CSV alone.
    save(pd.concat([full,rolls]),'data_only')
    save(pd.concat([ids1,ids2]),'data_only_groups')
    if data_only:return
    # Secondary comparisons only. Prior forecasts are opened after data-only numbers are fixed.
    p,cloud=reference_only()
    table,ids3=study(d,'rolling',[calendar()]*3,p)
    pd.testing.assert_frame_equal(ids2,ids3)
    pd.testing.assert_frame_equal(rolls,table[rolls.columns])
    group,ids4=study(d,'v2_cloud',cloud,p)
    save(ids4,'cloud_groups')
    all_t=pd.concat([table,group])
    save(all_t,'reference_comparison')
    print(all_t[['sample','metric','members','n','truth_spread','v2_spread','bound_at_v2_budget','score']].round(5).to_string(index=False))
    print(full[['sample','metric','members','n','truth_spread']].round(5).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-only',action='store_true')
    main(parser.parse_args().data_only)
