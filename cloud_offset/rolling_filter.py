"""Nested prequential test of yesterday vs. seven days in a day-factor filter."""
from base import *
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
from process import fit_field, get_fields, inverse
from observed import classify
from conditional import fit_nuisance
from filter_check import prior, conditional_distribution, physical, coefficients
from structure import fit_pooled, THETA
import gaussian as gj
from common import cases


def extract(f,ft,g,settings):
    w=sky.recover(f,ft)
    a,h,v=get_fields(w,g)['actual']
    y,_,bad_a=inverse(a,h,v,settings['actual'][0])
    z,_,bad_z=inverse(*get_fields(w,g)['nwp'],settings['nwp'][0])
    k=classify(y,h,settings['actual'][1])[0]
    return SimpleNamespace(k=k,mask=h,z=z,a=y,outside=bad_a.sum()+bad_z.sum())


def calibrate(train,model):
    f,ft,g,t,y=arrays(train)
    w=sky.recover(f,ft)
    k=panel.state_train(model,train).argmax(1)
    settings={name:fit_field(*part,k,name) for name,part in get_fields(w,g).items()}
    past=extract(f,ft,g,settings)
    assert past.outside==0
    past.day=np.tile(np.arange(1,len(g)//3+1),3)
    init={}
    for j in range(3):
        ix=past.k==j
        th,_,_=gj.spec(past.a[ix],past.z[ix],past.mask[ix],settings['actual'][1][j],
                      settings['nwp'][1][j],'shared','general')
        init[j,'all','shared','general']=(th,None,None)
    # Only optimization starting points above; all parameters fit jointly on this prefix.
    params=fit_pooled(init,'all',False,d=past)
    models=[(par[0],'shared','general') for par in params]
    coeff=coefficients(past,models)
    nuisance=fit_nuisance(train,past.k,settings['actual'][0])
    return dict(models=models,settings=settings,nuisance=nuisance,coeff=coeff)


def estimate(context,x):
    models,settings=context['models'],context['settings']
    w=sky.recover(x.f,x.ft)
    z,_,bad=inverse(w['proxy'],np.ones_like(x.f,bool),np.zeros(len(x.s)),settings['nwp'][0])
    flat=lambda a:a.reshape(-1,N)
    h=extract(flat(x.hf),flat(x.hft),flat(x.hg),settings)
    n=len(x.s)
    dist={'none':(np.zeros((n,2)),np.tile(np.eye(2),(n,1,1)))}
    for size in (1,7):dist.update(prior(h,models,context['coeff'],size))
    out={}
    for name,state in dist.items():
        mu,var=conditional_distribution(models[1],z,state)
        g,y=physical(x,w,context['nuisance'],mu,var,settings['actual'][0])
        out[name]=g,y
    return out,int(bad.sum()),int(h.outside)


def one(cut):
    d=load_data(365)
    train=prefix(d,cut)
    m=v2.fit(train)
    all_days=list(cases(d,cut,'dev'))
    pairs=[(h,f) for key,h,f,obs in all_days]
    x=make_input(pairs)
    p=panel.forecast(m,x,panel.state_train(m,train).mean(0))
    select=p.pick==1
    ctx=calibrate(train,m)
    predictions,bad,bad_hist=estimate(ctx,x.select(select))
    params=ctx['coeff']
    a,b,c=ctx['settings']['actual'][0]
    low,high,_=ctx['settings']['nwp'][0]
    calibration=dict(cut=cut,cloud_count=select.sum(),outside_today=bad,outside_history=bad_hist,
          low=a,high=b,season=c,f_low=low,f_high=high,actual_pooled=params['pooled'][0],
          extra_pooled=params['pooled'][1],actual_cloud=params['cloud_only'][0],extra_cloud=params['cloud_only'][1],
          **dict(zip(THETA,ctx['models'][1][0])))
    # The observation is opened only here.
    y=targets([entry[3] for entry,keep in zip(all_days,select) if keep])
    keys=pd.DataFrame([entry[0] for entry,keep in zip(all_days,select) if keep],columns=KEYS)
    keys['offset']=np.tile(np.arange(7,32),3)[select]
    base=p.pred[select]
    gmean=p.B[select].sum(1)
    rows=[]
    for key,(g,ratio) in predictions.items():
        delta=ratio-predictions['none'][1]
        changed=np.clip(base+delta,0,1)
        e0=100*(y.y-base).mean(1)
        rows.append(keys.assign(history=key,raw_bias=e0,energy_err=(y.g-g).sum(1)/gmean,
                        power_err=100*(y.y-ratio).mean(1),adjustment=100*delta.mean(1),
                        residual=100*(y.y-changed).mean(1),v2=loss(base,y.y),probe=loss(changed,y.y)))
    return calibration,pd.concat(rows,ignore_index=True)


def summarize(table):
    from scoring import draws
    t=table.loc[table.history=='none'].sort_values(KEYS,ignore_index=True)
    assert len(t)==231
    known=load('cloud_forward').sort_values(KEYS,ignore_index=True)
    pd.testing.assert_frame_equal(t[KEYS],known[KEYS])
    np.testing.assert_allclose(t.v2,known.v2,atol=1.e-9,rtol=0)
    weights=draws(t)
    rows=[]
    for key,a in table.groupby('history'):
        f=a.sort_values(KEYS,ignore_index=True)
        pd.testing.assert_frame_equal(t[KEYS],f[KEYS])
        for label,g in [('all',f),('earlier',f[f.cut.isin(DEV)]),('later',f[f.cut.isin(CHECK)]),
              ('eight_day',f[f.offset.isin([7,15,23,31])]),*f.groupby('site'),*f.groupby('cut')]:
            base=t.loc[g.index]
            r=g.v2-g.probe
            q=g.raw_bias**2-g.residual**2
            point=r.mean()
            row=dict(group=label,history=key,n=len(g),v2=g.v2.mean(),nmae=g.probe.mean(),
              point_gain=point,adjustment_mae=g.adjustment.abs().mean(),
              mse_reduction=q.sum()/(g.raw_bias**2).sum(),
              hit_rate=(g.raw_bias*g.adjustment>0).mean() if key!='none' else np.nan,
              energy_reduction=1-(g.energy_err**2).sum()/(base.energy_err**2).sum(),
              power_reduction=1-(g.power_err**2).sum()/(base.power_err**2).sum(),
              positive_cuts=(r.groupby(g.cut).mean()>0).sum(),without_best=r.drop(r.idxmax()).mean())
            if label in ('all','earlier','later'):
                w=weights[:,g.index]
                row['gain_lower'],row['gain_upper']=interval((w@r.values)/w.sum(1))
                row['mse_lower'],row['mse_upper']=interval((w@q.values)/(w@g.raw_bias.values**2))
                row['min_without_cut']=min(r[g.cut!=j].mean() for j in g.cut.unique())
            rows.append(row)
    return save(rows,'rolling_filter_scores')


def main(jobs):
    check()
    output=[]
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        for a,t in workers.map(one,DEV+CHECK):
            output.append((a,t))
            print(a['cut'],len(t)//5,'cloud cases',flush=True)
    save([u for u,_ in output],'rolling_parameters')
    table=save(pd.concat([u for _,u in output],ignore_index=True),'rolling_filter_days')
    result=summarize(table)
    print(result[(result.group.isin(['all','earlier','later']))&(result.history!='none')][
     ['group','history','n','point_gain','gain_lower','gain_upper','mse_reduction','hit_rate']].round(6).to_string(index=False))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=4)
    main(p.parse_args().jobs)
