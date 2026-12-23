"""Fixed chronological validation, plus strictly prequential error targets."""
from base import *
import signals as sg
from common import cases


def path_features(context,x):
    model,mass,my,mz=context
    p=panel.forecast(model,x,mass)
    return p,sg.inputs(p,my,mz)


def training(train,context):
    x,y=train_pairs(train)
    p,a=path_features(context,x)
    s=pd.concat([a,sg.observations(p,y)],axis=1)
    # Cloudy gate comes from the forecast and the 7 days of measured history.
    return s.loc[s.pick==1].reset_index(drop=True)


def val_inputs(d,cut):
    obs=list(cases(d,cut,'dev'))
    t=pd.DataFrame([key for key,h,f,today in obs],columns=KEYS)
    t['offset']=np.tile(np.arange(7,32),3)
    pairs=[]
    for key,h,f,today in obs:
        assert list(f)==KNOWN and len(h)==7*N and len(f)==N
        assert h.time.min()>=d.time.min()+pd.Timedelta(days=cut)
        assert h.site.iat[0]==f.site.iat[0] and h.time.max()+pd.Timedelta(minutes=15)==f.time.min()
        pairs.append((h,f))
    return t,make_input(pairs),[v[3] for v in obs]


def after_prediction(index,features,p,y,point,delta,baseline_raw):
    """Scoring only. These labels can become training inputs at a strictly later cutoff."""
    t=pd.concat([index,features,sg.observations(p,y)],axis=1)
    level=point.add_prefix('energy__')
    raw=(point.subtract(features.raw_f,axis=0)).add_prefix('gap__')
    raw['gap__mean']=baseline_raw
    for key in ('history','history_lags'):
        # A history-only model cannot subtract today's raw forecast.
        del raw['gap__'+key]
    err={}
    for name,hat in delta.items():
        err['g__'+name]=hat[:,0]
        err['power__'+name]=hat[:,1]
        # Unit adjustment distributed over the daylight envelope. No nighttime power.
        shift=hat[:,1,None]*.01*p.B/p.B.mean(1,keepdims=True)
        out=np.clip(p.pred+shift,0,1)
        assert (out[p.B==0]==0).all()
        err['point__'+name]=loss(out,y.y)
    all_data=pd.concat([t,level,raw,pd.DataFrame(err)],axis=1)
    assert np.isfinite(all_data.select_dtypes('number')).all().all()
    return t,all_data


def run():
    check()
    d=load_data(365)
    record=[]; prior=[]; train_size=[]
    for cut in (45,)+DEV+CHECK:
        train=prefix(d,cut)
        context=sg.population(train)
        index,x,observed=val_inputs(d,cut)
        p,features=path_features(context,x)
        if cut==45:
            prior.append(pd.concat([index,features,sg.observations(p,targets(observed))],axis=1))
            continue
        past=pd.concat(prior,ignore_index=True)
        assert (pd.to_datetime(past.date)<=train.time.max()).all()
        assert not past.duplicated(['site','date']).any()
        past=past[past.pick==1].reset_index(drop=True)
        ref=training(train,context)
        point=sg.predict_level(ref,features)
        delta=sg.predict_errors(past,features)
        # No training or prediction routine receives the observations in 'observed'.
        t,table=after_prediction(index,features,p,targets(observed),point,delta,ref.raw_bias.mean())
        prior.append(t)
        record.append(table)
        train_size.append(dict(cut=cut,n_level=len(ref),n_bias=len(past),n_cloud=(p.pick==1).sum(),
                        level_mean=ref.actual.mean(),raw_mean=ref.raw_bias.mean()))
    data=pd.concat(record,ignore_index=True)
    save(train_size,'prefixes')
    old=pd.read_csv(ASSESSED/'days.csv')[KEYS+['v2','bias2','weather','reference']]
    a=data.merge(old,on=KEYS,validate='1:1',how='left')
    assert len(a)==675 and not a.duplicated(['date','site']).any()
    np.testing.assert_allclose(a.nmae,a.v2,rtol=0,atol=1.e-8)
    np.testing.assert_allclose(a.power_bias,-a.bias2,rtol=0,atol=1.e-8)
    np.testing.assert_array_equal(np.array(NAMES)[a.pick],a.weather)
    assert np.all((a.pick==1)==(a.reference==NAMES[1]))
    save(a,'all_forward')
    cloud=save(a[a.pick==1].reset_index(drop=True),'cloud_forward')
    print(pd.DataFrame(train_size).to_string(index=False))
    print('Rows, no-history forecast gate disagreement',len(a),
             ((a.pick==1)!=(a.no_history==1)).sum())
    print('Cloudy cases',len(cloud),
             'power bias MAE',cloud.power_bias.abs().mean(),'nMAE',cloud.v2.mean())
    return cloud


if __name__=='__main__':run()
