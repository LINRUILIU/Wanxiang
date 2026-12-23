"""Direct power endpoint. Can we predict a cloudy day's capacity-normalized output?

Every method knows the same weather group and deterministic daylight envelope.
The reference is the prefix average level in this exposure scale. All main errors
are then measured in actual units of percent capacity, including night.
"""
from base import *
from forward import val_inputs, path_features
import signals as sg
from scoring import draws

FITS=['mean','history','daily_nwp','forecast','forecast_history','v2']
COMPARISONS=[('mean',m) for m in FITS[1:]]+[('forecast','forecast_history'),('daily_nwp','forecast')]
REPS=10000


def run_fold(data,cut):
    train=prefix(data,cut)
    context=sg.population(train)
    x,y=train_pairs(train)
    p,ref=path_features(context,x)
    ref['power']=100*y.y.mean(1)/(p.B.mean(1)/1000)
    ref=ref.loc[ref.pick==1].reset_index(drop=True)
    index,test,truth=val_inputs(data,cut)
    p,feat=path_features(context,test)
    keep=p.pick==1
    feat=feat[keep].reset_index(drop=True)
    result=index.loc[keep].reset_index(drop=True)
    a=result['exposure']=p.B[keep].mean(1)/1000
    result['mean']=ref.power.mean()*a
    result['history']=a*sg.regress(ref,feat,ref.power,regularized=sg.SHORT)
    result['daily_nwp']=a*sg.regress(ref,feat,ref.power,['level'])
    result['forecast']=a*sg.regress(ref,feat,ref.power,sg.CORE)
    result['forecast_history']=a*sg.regress(ref,feat,ref.power,sg.CORE,sg.SHORT)
    result['v2']=100*p.pred[keep].mean(1)
    # Within the gate, the same-day cloudy branch does not use the 7-day path.
    np.testing.assert_array_equal(p.pred[keep],p.powers[keep,1])
    # Open measurements only after all predictors have finished.
    obs=targets(truth).y[keep]
    result['actual']=100*obs.mean(1)
    # One-sided nMAE derivatives for a unit change in daily power, applied
    # proportionally to the solar envelope. Used only as diagnostic scores.
    diff=obs-p.pred[keep]
    shape=p.B[keep]/p.B[keep].mean(1,keepdims=True)
    for name,s in [('up',1.),('down',-1.)]:
        movable=p.pred[keep]<1 if s>0 else p.pred[keep]>0
        signed=shape*movable*np.where(diff==0,-1.,s*np.sign(diff))
        result['gain_slope_'+name]=signed.mean(1)
        step=1e-8
        test_shift=np.clip(p.pred[keep]+s*shape*step,0.,1.)
        check=(abs(diff)-abs(obs-test_shift)).mean(1)/step
        np.testing.assert_allclose(check,signed.mean(1),atol=1e-7,rtol=0)
    return result


def summarize(d):
    outputs=[]
    W=draws(d)
    for label,t in [('all',d),('earlier',d[d.cut.isin(DEV)]),('later',d[d.cut.isin(CHECK)]),
            ('eight_day',d[d.offset.isin([7,15,23,31])]),('no_largest',d.drop(
              d.nlargest(int(np.ceil(len(d)*.05)),'v2_point_error').index)),*d.groupby('site'),*d.groupby('cut')]:
        for scale in ('capacity','per_exposure'):
            unit=t.exposure if scale=='per_exposure' else np.ones(len(t))
            for old,new in COMPARISONS:
                e0=(t.actual-t[old])/unit
                e1=(t.actual-t[new])/unit
                delta=e0**2-e1**2
                denom=e0**2
                row=dict(group=label,unit=scale,base=old,method=new,n=len(t),
                    base_mae=abs(e0).mean(),mae=abs(e1).mean(),base_rmse=np.sqrt(denom.mean()),
                    rmse=np.sqrt((e1**2).mean()),r2=delta.sum()/denom.sum(),
                    positive_cuts=int((delta.groupby(t.cut).sum()>0).sum()))
                if label in ['all','earlier','later']:
                    weights=W[:,t.index]
                    row['lower'],row['upper']=interval((weights@delta.values)/(weights@denom.values))
                    row['leave_min']=min(delta[t.cut!=k].sum()/denom[t.cut!=k].sum() for k in t.cut.unique())
                outputs.append(row)
    return save(outputs,'power_scores')


def wrong_day(d,known):
    """Exploratory placebo. Shuffle proposed normalized increments AFTER prediction.

    This preserves the site, forecast class, cutoff and common daily exposure.
    Dates within groups need not be exchangeable. No formal null p-values.
    """
    t=load('rolling_filter_days').query('history=="cloud_only_7"').sort_values(KEYS,ignore_index=True)
    pd.testing.assert_frame_equal(t[KEYS],d[KEYS])
    comparisons=[('forecast_vs_mean',d['mean'],d.forecast-d['mean']),
        ('v2_vs_mean',d['mean'],d.v2-d['mean']),
        ('history_beyond_forecast',d.forecast,d.forecast_history-d.forecast),
        ('history_beyond_v2',d.v2,known.power__history),
        ('filter_beyond_v2',d.v2,t.raw_bias-t.residual)]
    rng=np.random.default_rng(RNG_SEED+370)
    idx=np.empty((REPS,len(d)),dtype=int)
    for _,g in d.groupby(['cut','site']):
        # Permutations, including fixed points. One cell has only one observation.
        order=rng.random((REPS,len(g))).argsort(axis=1)
        idx[:,g.index]=g.index.to_numpy()[order]
    assert np.all(np.sort(idx,axis=1)==np.arange(len(d)))
    records=[]
    for name,base,delta in comparisons:
        e=(d.actual-base).values
        action=delta.values
        exposure=d.exposure.values
        proposed=(action/exposure)[idx]*exposure
        estimate=1-((e-action)**2).sum()/(e@e)
        shuffled=1-((e-proposed)**2).sum(1)/(e@e)
        shuffled_hits=(e*proposed>0).mean(1)
        lo,hi=interval(shuffled)
        low,high=interval(shuffled_hits)
        records.append(dict(probe=name,n=len(d),reps=REPS,r2=estimate,wrong_mean=shuffled.mean(),
                  wrong_lo=lo,wrong_hi=hi,alignment_gain=estimate-shuffled.mean(),
                  hit=(e*action>0).mean(),wrong_hit=shuffled_hits.mean(),wrong_hit_lo=low,wrong_hit_hi=high))
    return save(records,'power_alignment')


def directions(d):
    """Post-hoc explanation of sign accuracy. Do not tune or apply any correction."""
    W=draws(d)
    table=load('rolling_filter_days')
    out=[]
    for history,f in table.groupby('history'):
        if history=='none':continue
        x=f.sort_values(KEYS,ignore_index=True)
        pd.testing.assert_frame_equal(x[KEYS],d[KEYS])
        assert np.all(x.adjustment!=0)
        s=np.sign(x.adjustment)
        x['correct']=(x.raw_bias*s>0).astype(float)
        x['magnitude']=x.adjustment.abs()
        x['error_size']=x.raw_bias.abs()
        x['gain']=x.v2-x.probe
        x['signed_power']=x.raw_bias*s
        x['slope']=np.where(s>0,d.gain_slope_up,d.gain_slope_down)
        for label,g in [('all',x),('earlier',x[x.cut.isin(DEV)]),('later',x[x.cut.isin(CHECK)])]:
            w=W[:,g.index]
            r=dict(history=history,group=label,n=len(g),hits=int(g.correct.sum()))
            for key in ('correct','signed_power','slope','gain'):
                r[key]=g[key].mean()
                r[key+'_lo'],r[key+'_hi']=interval((w@g[key].values)/w.sum(1))
            for correct,name in [(1,'right'),(0,'wrong')]:
                q=g[g.correct==correct]
                for key in ('magnitude','error_size','gain'):
                    r[name+'_'+key]=q[key].mean()
            out.append(r)
    return save(out,'power_directions')


def main():
    data=load_data(365)
    d=pd.concat([run_fold(data,cut) for cut in DEV+CHECK],ignore_index=True).sort_values(KEYS,ignore_index=True)
    known=load('cloud_forward').sort_values(KEYS,ignore_index=True)
    pd.testing.assert_frame_equal(d[KEYS],known[KEYS])
    np.testing.assert_allclose(d.actual-d.v2,known.power_bias,atol=1.e-9,rtol=0)
    np.testing.assert_allclose(d.v2,known.v2_power,atol=1.e-9,rtol=0)
    d['v2_point_error']=known.nmae
    save(d,'power_levels')
    r=summarize(d)
    directions(d)
    print(r.query('group=="all" and unit=="capacity"').round(5).to_string(index=False))
    print(wrong_day(d,known).round(5).to_string(index=False))


if __name__=='__main__':main()
