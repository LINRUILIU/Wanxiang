"""Exact in-sample floors for methods with one common amplitude per station-day.

Fits use the answer key on purpose. This is a retrospective diagnostic, never
a forecast. All values are fractions of capacity except the reported nMAE.
"""
import argparse
from matched import np,pd,OUT,calendar,read,save,reference_only,SITES


def optimum(x,y,kind):
    """Allow nonnegative scaling or a daytime-only signed shift, with clipping.

    All losses are piecewise linear in a common daily coefficient. Check both
    ends of each linear piece, including the saturation and target crossings.
    """
    care=x>0
    if not care.any():
        return float(100*np.mean(abs(y))),1. if kind=='scale' else 0.
    a=x[care];b=y[care]
    if kind=='scale':
        points=np.unique(np.r_[0.,1.,b/a,1/a])
        pred=points[:,None]*a
    else:
        assert kind=='offset'
        points=np.unique(np.r_[-1.,0.,1.,b-a,-a,1.-a])
        pred=points[:,None]+a
    err=np.abs(np.clip(pred,0.,1.)-b).sum(1)+abs(y[~care]).sum()
    best=err.argmin()
    score=100*err[best]/len(x)
    assert score<=100*np.mean(abs(np.clip(x,0.,1.)-y))+1.e-10
    return score,points[best]


def study(data,ids,base):
    out=[]
    for s,days in enumerate(ids):
        for i in days:
            y=data[s,i,:,4]
            x=base[s,i]
            scale,a=optimum(x,y,'scale')
            offset,b=optimum(x,y,'offset')
            out.append(dict(site=SITES[s],day=i+1,raw=100*abs(y-np.clip(x,0,1)).mean(),
                            scale_floor=scale,offset_floor=offset,choose_one_floor=min(scale,offset),
                            best_scale=a,best_offset_pct=100*b))
    return pd.DataFrame(out)


def run(data_only=False):
    OUT.mkdir(exist_ok=True)
    _,d=read()
    assert np.all((d[...,4]>=0)&(d[...,4]<=1)) and np.min(d[...,0])>=0
    # Unit conversion is arbitrary for the unrestricted daily scale family.
    x=d[...,0]/1000.
    full=study(d,[np.arange(7,365)]*3,x)
    save(full,'raw_oracle_days')
    r=full[full.day.isin(calendar()+1)].reset_index(drop=True)
    assert len(r)==675
    raw_summary=pd.DataFrame([dict(sample=tag,n=len(g),scale_floor=g.scale_floor.mean()) for tag,g in
        [('all_legal',full),('rolling',r)]])
    save(raw_summary,'raw_scale_floor')
    print(raw_summary.round(6).to_string(index=False))
    if data_only:return
    # Existing forecast curves are used only in a separate restricted-class comparison.
    p,cloud=reference_only()
    v=study(d,[calendar()]*3,p/100)
    pd.testing.assert_frame_equal(r[['day','site']],v[['day','site']])
    v['cloud']=[day-1 in cloud[SITES.index(site)] for day,site in zip(v.day,v.site)]
    assert abs(v.raw.mean()-2.198057367135206)<1e-9 and v.cloud.sum()==231
    save(v,'v2_oracle_days')
    results=[]
    for level,sub in [('rolling',np.ones(len(v),bool)),('v2_cloud',v.cloud),
                      ('early',v.day<=205),('late',v.day>205)]:
        a=r[sub];b=v[sub]
        results.append(dict(sample=level,n=len(a),raw_nwp_scale_floor=a.scale_floor.mean(),
            v2=b.raw.mean(),v2_scale_floor=b.scale_floor.mean(),v2_offset_floor=b.offset_floor.mean(),
            v2_choose_one_floor=b.choose_one_floor.mean(),v2_scale_max_gain=(b.raw-b.scale_floor).mean()))
    t=pd.DataFrame(results)
    save(t,'daily_floors')
    print(t.round(6).to_string(index=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-only',action='store_true')
    run(parser.parse_args().data_only)
