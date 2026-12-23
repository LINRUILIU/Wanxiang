"""Are there grounds for an asymmetric loss or new independent gate evidence?

This module reads only the already scored 405 days. It does not choose a
threshold, modify the posterior, or score a new prediction.
"""
from panel import *
from paired import summarize_gain,make_weights

def cost(t,w,subset,key):
    # Difference of two predictions on each actual day, split by observed class.
    # Exclude mixed days from this two-way comparison.
    res=dict(group=key,n=int(subset.sum()))
    average=[];draws=[]
    for j,name in [(0,'low_to_high'),(2,'high_to_low')]:
        ix=subset&(t.process_ref==j)
        d=t[ix]
        excess=d['cost_'+str(2-j)]-d['cost_'+str(j)]
        weights=w[:,ix]
        n=weights.sum(1)
        boot=(weights@excess.to_numpy())/np.where(n>0,n,np.nan)
        res.update({name:excess.mean(),name+'_n':len(d),
            name+'_median':excess.median(),name+'_per_sun':(excess/d.exposure).mean(),
            name+'_lo':np.nanquantile(boot,.025),name+'_hi':np.nanquantile(boot,.975)})
        average.append(excess.mean());draws.append(boot)
    res['difference']=average[0]-average[1]
    res['lower'],res['upper']=np.nanquantile(draws[0]-draws[1],[.025,.975])
    res['two_action_indifference']=average[0]/sum(average)
    return res

def rare_transitions(t,w):
    # Compare counts only; neither the day's measured state nor its outcome is
    # available to choose a forecast ahead of time.
    out=[]
    for name,sel in [('all',t.pred>=0),('dev',t.phase=='dev'),('later',t.phase!='dev')]:
        for prev in ([0],[2],[0,2]):
            loc=sel&t.prev.isin(prev)
            u=t[loc]
            target=2-u.prev.to_numpy()
            expected=rows(u[['prior_0','prior_1','prior_2']].to_numpy(),target)
            event=(u.process_ref.to_numpy()==target).astype(int)
            a=w[:,loc]
            n=a.sum(1)
            boot=(a@(event-expected))[n>0]/n[n>0]
            out.append(dict(period=name,yesterday='either' if len(prev)>1 else str(prev[0]),
                n=len(u),expected=expected.sum(),observed=event.sum(),
                wrong=((event==1)&(u.pred!=u.process_ref)).sum(),difference=(event-expected).mean(),
                lower=np.quantile(boot,.025),upper=np.quantile(boot,.975)))
    save(out,'jump_frequency')

def switches(t,f,b,p,r,arm):
    # Margins between any two classes are affine along a log-posterior blend.
    # Solve one crossing exactly. Do not search for an optimal coefficient.
    i=f.choice.values
    logp=np.log(np.maximum(1e-250,p))
    logr=np.log(np.maximum(1e-250,r))
    start=rows(logp,i)[:,None]-logp
    end=rows(logr,i)[:,None]-logr
    cross=np.divide(start,start-end,out=np.full_like(start,np.inf),where=end<-1e-9)
    first=cross.min(1)
    np.testing.assert_array_equal(np.isfinite(first),i!=b.choice.values)
    ref=f.process_ref.to_numpy()
    out=t[KEYS+['pred','process_ref','prev','history_invariant']].copy()
    out=out.assign(direction=arm,to=b.choice,wrong=i!=ref,changed=i!=b.choice,
                before=rows(p,ref),after=rows(r,ref),power_gain=b.gain,
                next_choice=np.where(np.isfinite(first),cross.argmin(1),-1),
                first_crossing=np.where(np.isfinite(first),first,np.nan))
    return out[out.wrong|out.changed]

def main():
    t=read('evidence_days').merge(read('budget_days')[KEYS+['process_ref','exposure']],on=KEYS,validate='1:1')
    mobile=~t.history_invariant
    dev=t.phase=='dev'
    masks=[('all',t.pred>=0),('dev',dev),('later',~dev),('movable',mobile),
           ('movable_dev',mobile&dev),('movable_later',mobile&~dev),('conflict',t.prior_disagrees)]
    w=make_weights(t)
    rare_transitions(t,w)
    stats=save([cost(t,w,ix,key) for key,ix in masks],'decision_cost')
    print(stats[['group','n','low_to_high_n','high_to_low_n','low_to_high','high_to_low','difference','lower','upper']].round(4).to_string(index=False))
    # Orthogonality check. The score is the instantaneous improvement in label
    # log probability as one moves from v2 toward a source on a log-odds scale.
    # This derivative is computed only at v2. No weights are estimated or chosen.
    q=read('gate_days')
    cols=['p_0','p_1','p_2']
    def align(arm):
        sub=t[KEYS].merge(q[q.probe==arm],on=KEYS,how='left',validate='1:1')
        assert len(sub)==len(t) and np.all(sub.process_ref==t.process_ref)
        return sub
    f=align('frozen')
    out=t[KEYS+['pred','ref','process_ref']].copy()
    fields=[];changes=[]
    for arm in ('add_temp','site_prior','lag_two','full_density','no_hist'):
        b=align(arm)
        p=norm(f[cols].to_numpy())
        r=norm(b[cols].to_numpy())
        changes.append(switches(t,f,b,p,r,arm))
        delta=np.log(np.maximum(1e-250,r))-np.log(np.maximum(1e-250,p))
        delta-=(p*delta).sum(1,keepdims=True)
        out[arm+'_score']=rows(delta,t.process_ref.values)
        out[arm+'_old_score']=rows(delta,t.ref.values)
        out[arm+'_log_gain']=f.logloss-b.logloss
        out[arm+'_brier_gain']=f.brier-b.brier
        fields.extend([arm+suffix for suffix in ['_score','_old_score','_log_gain','_brier_gain']])
    save(out,'decision_days')
    hits=save(pd.concat(changes,ignore_index=True),'evidence_directions')
    simplex=hits[hits.direction.isin(['add_temp','site_prior','full_density'])&hits.wrong]
    assert not simplex.changed.any()
    a=summarize_gain(out,fields,'decision',masks[3:])
    print(a[(a.group=='all')&~a.probe.str.contains('old_score|brier')][
        ['probe','gain','lower','upper','positive_cuts','min_leave_cut','max_leave_cut']].round(5).to_string(index=False))
if __name__=='__main__':main()
