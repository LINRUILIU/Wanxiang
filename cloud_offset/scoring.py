"""Prequential performance and incremental information. No in-sample R²."""
from base import *

PAIRS={'energy':('actual','mean'),'gap':('raw_bias','mean'),
       'power':('power_bias','zero'),'g':('g_resid','zero')}
GROUPS=('all','earlier','later','eight_day','no_largest')
COMPARE=[('daily_nwp','forecast'),('forecast','forecast_history'),('forecast','forecast_lags'),
         ('rich','rich_history'),('nonlinear','nonlinear_history'),('v2','forecast')]
REPS=10000


def draws(t):
    # Each forecast block has 25 consecutive dates. Sample whole sites together.
    W=np.empty((REPS,len(t)),dtype=np.int16)
    rng=np.random.default_rng(RNG_SEED)
    for cut,part in t.groupby('cut'):
        ids=part.offset.to_numpy()-7
        W[:,part.index]=circular_weights(25,7,REPS,rng)[:,ids]
    return W


def summarize(a,b,y):
    u=(a-y)**2; v=(b-y)**2
    return 1-u.sum()/v.sum(),np.sqrt(u.mean()),np.abs(a-y).mean()


def process(t,group,W=None):
    details=[];inc=[]
    for prefix,(target,ref) in PAIRS.items():
        y=t[target].to_numpy()
        columns={col.split('__')[1]:t[col].to_numpy() for col in t if col.startswith(prefix+'__')}
        start=(y-columns[ref])**2
        for name,hat in columns.items():
            raw=(y-hat)**2
            gain=start-raw
            r2,rmse,mae=summarize(hat,columns[ref],y)
            row=dict(group=group,kind=prefix,method=name,n=len(y),dates=t.date.nunique(),
                    r2=r2,rmse=rmse,mae=mae,mean_err=(y-hat).mean(),base_mse=start.mean(),
                    delta_mae=np.mean(abs(y-columns[ref]))-mae)
            cut_gains=[np.sum(gain[t.cut.values==cut]) for cut in sorted(set(t.cut))]
            if len(cut_gains)>1:
                rem=[1-raw[t.cut.values!=c].sum()/start[t.cut.values!=c].sum() for c in sorted(set(t.cut))]
                row.update(positive_cuts=sum(i>0 for i in cut_gains),leave_min=min(rem),leave_max=max(rem))
            if W is not None:row['lower'],row['upper']=interval((W@gain)/(W@start))
            if prefix=='power':
                d=(t.nmae-t['point__'+name]).to_numpy()
                row.update(point_gain=d.mean(),mae_base_power=t.nmae.mean(),nmae=t['point__'+name].mean())
                if name!='zero':
                    hit=1.*(hat*y>0)
                    row.update(hit_rate=hit.mean(),hits=int(hit.sum()))
                if W is not None:
                    n=W.sum(1)
                    row['gain_lower'],row['gain_upper']=interval((W@d)/n)
                    if name!='zero':row['hit_lower'],row['hit_upper']=interval((W@hit)/n)
            details.append(row)
        for a,b in COMPARE:
            if a not in columns or b not in columns:continue
            ua=(y-columns[a])**2
            ub=(y-columns[b])**2
            diff=ua-ub
            item=dict(group=group,kind=prefix,base=a,add=b,n=len(y),
                    extra_fraction=diff.sum()/ua.sum(),r2_points=diff.sum()/start.sum())
            if W is not None:item['lower'],item['upper']=interval((W@diff)/(W@ua))
            inc.append(item)
    return details,inc


def main():
    t=load('cloud_forward')
    full=load('all_forward')
    assert len(t)==231 and len(full)==675
    assert (t.no_history==1).all()
    assert ((t.v2_energy-t.actual)+t.g_resid).abs().max()<1e-9
    assert np.max(abs(t['power__zero']))==0.
    w=draws(t)
    q=t.nlargest(int(np.ceil(len(t)*.05)),'nmae')
    groups=[('all',t),('earlier',t[t.cut.isin(DEV)]),('later',t[t.cut.isin(CHECK)]),
            ('eight_day',t[t.offset.isin([7,15,23,31])]),('no_largest',t.drop(q.index)),
            ('nwp_gate',full[full.no_history==1]),
            *[('site_'+s,sub) for s,sub in t.groupby('site')],
            *[('cut_'+str(c),sub) for c,sub in t.groupby('cut')]]
    summary=[];deltas=[]
    for name,sub in groups:
        tab,pairs=process(sub,name,w[:,sub.index] if name in ('all','earlier','later') else None)
        summary.extend(tab)
        deltas.extend(pairs)
    s=save(summary,'forward_scores')
    i=save(deltas,'forward_increments')
    for kind,names in [('energy',['v2','history','forecast','daily_nwp','forecast_history']),
                       ('gap',['v2','forecast']),('power',['zero','history','forecast','forecast_history','nonlinear_history'])]:
        print(kind,s[(s.group=='all')&(s.kind==kind)&s.method.isin(names)][['method','n','r2','lower','upper','positive_cuts','leave_min','mae','point_gain','hit_rate']].round(5).to_string(index=False))
    print(i[(i.group=='all')&(i.kind=='energy')].round(5).to_string(index=False))


if __name__=='__main__':main()
