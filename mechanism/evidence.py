"""Isolate evidence for state selection. Curves and power response stay frozen."""
from panel import *

def logsd(x,mask):
    dx=np.diff(x,axis=1)
    mid=weighted_mean(dx,mask)
    var=weighted_mean((dx-mid[:,None])**2,mask)
    return .5*np.log(np.maximum(1e-14,var))

def features(proxy,z,env):
    # Every contrast except RAW_PAIR uses exactly the same full-day z mean.
    day=(env[:,1:]>0)&(env[:,:-1]>0)
    night=(env[:,1:]==0)&(env[:,:-1]==0)
    allm=np.ones(day.shape,bool)
    assert day.sum(1).min()>=32 and night.sum(1).min()>=32
    out={}
    def add(key,d,x=z,mu=z):
        out[key]=(np.column_stack((mu.mean(1),logsd(x,d))),d.sum(1))
    add("full",allm)
    add("raw_sd",allm,proxy)
    add("raw_pair",allm,proxy,proxy)
    add("daylight",day)
    add("dark",night)
    for n in (12,24,32):
        # Daylight samples around solar noon, half night samples on each side.
        # Never connect the two separated pieces of the night by a fake difference.
        r=day.cumsum(1)-(day.sum(1,keepdims=True)-n)//2
        md=day&(r>=1)&(r<=n)
        mn=night&((night.cumsum(1)<=n//2)|(night[:,::-1].cumsum(1)[:,::-1]<=n//2))
        assert np.all(md.sum(1)==n) and np.all(mn.sum(1)==n)
        add("day"+str(n),md)
        add("night"+str(n),mn)
    # Order-destroying control: the same permutation of slots at fit and scoring.
    # A single seeded permutation is applied to every date including training.
    order=np.random.default_rng(SEED).permutation(N)
    add("reordered",allm,z[:,order])
    return out

def gaussian(tr,prob,ts):
    rate=prob/prob.sum(0)
    mu=rate.T@tr
    d=tr[:,None,:]-mu
    cov=np.einsum('nk,nki,nkj->kij',rate,d,d)+np.diag([.02,.00045])
    return loggauss(ts,mu,cov)

def total_variation(q1,q2):
    return .5*np.abs(q1-q2).sum(-1)

def bounds_ll(ll,A):
    # Among all prior vectors obtainable as v @ A, v on the probability
    # simplex, an emission winner remains on top iff it beats the competitors
    # at all three vertices. This result is specific to the fitted matrix.
    lead=ll.argmax(1)
    score=ll[:,None,:]+np.log(A[None,:,:])
    mask=np.eye(3,dtype=bool)[lead,None,:]
    gap=(score*mask).sum(-1)-np.where(mask,-np.inf,score).max(-1)
    return gap.min(-1),gap.max(-1),score.argmax(2)

def topgap(a):
    s=np.sort(a,axis=1)
    return s[:,-1]-s[:,-2]

def main():
    days=[];predictions=[]
    for cut,train,p,y,t in folds():
        trf,trft,*_=arrays(train)
        signal,en,_,_=v2._cloud(trf,trft)
        prob=state_train(p.model,train)
        z=v2._logit(signal,*p.model[1][1])
        source=features(signal,z,en)
        target=features(p.proxy,p.z,p.env)
        dist={}
        for name,(u,cnt) in target.items():
            lik=gaussian(source[name][0],prob,u)
            dist[name]=(posterior(lik,p.prior),cnt)
        np.testing.assert_allclose(dist['full'][0],p.q,atol=2e-12)
        counts=np.full(p.n,95)
        dist.update(no_history=(posterior(p.ll,p.mass),counts),
            one_day=(posterior(p.ll,p.one),counts),
            level_only=(posterior(p.ll_level,p.prior),0),
            roughness_only=(posterior(p.ll_vol,p.prior),counts),
            history_only=(p.prior,0),uniform_prior=(posterior(p.ll,np.ones(3)/3),counts))
        truth,independent=actual_state(p,y)
        ref=truth.argmax(1)
        cost=loss(p.powers,y.y[:,None,:])
        nohist=dist['no_history'][0].argmax(1)
        A=p.model[1][0][-2]
        low,high,picks=bounds_ll(p.ll,A)
        prev=p.p_last.argmax(1)
        lwin=p.ll.argmax(1)
        fix=low>0
        assert np.all(p.pick[fix]==lwin[fix])
        assert np.all((picks==lwin[:,None]).all(1)==fix)
        ev=state_emission(p.model,p.x.hg[:,-1],p.x.ht[:,-1])
        last_only=norm(ev*p.model[1][0][-1])
        tab=t[KEYS+['phase','ref','pred','Main','NoHistory','MixtureMedian','confidence']].copy()
        tab=tab.assign(ref_p=truth.max(1),ref_without_history=independent.argmax(1),
            ref_nohist_p=independent.max(1),prev=prev,prev_p=p.p_last.max(1),
            tv_last=total_variation(last_only,p.p_last),tv_prior=total_variation(p.one,p.prior),
            tv_posterior=total_variation(p.q,dist['one_day'][0]),
            flat_choice=lwin,nohist=nohist,prior_choice=p.prior.argmax(1),
            mean_choice=dist['level_only'][0].argmax(1),
            log_margin=topgap(p.ll),min_log_margin=low,max_log_margin=high,history_invariant=fix,
            prior_disagrees=p.prior.argmax(1)!=lwin,history_changed=nohist!=p.pick,
            history_gain=t.NoHistory-t.Main,error=ref!=p.pick,hedge_gain=t.Main-t.MixtureMedian,
            prev_observed_changed=ref!=prev,z_mean=p.z.mean(1),sd_z=np.exp(target['full'][0][:,1]),
            sd_x=np.exp(target['raw_sd'][0][:,1]),sd_day=np.exp(target['daylight'][0][:,1]),
            sd_night=np.exp(target['dark'][0][:,1]))
        for k in range(3):
            tab['prior_'+str(k)]=p.prior[:,k]
            tab['ll_'+str(k)]=(p.ll-p.ll.max(1,keepdims=True))[:,k]
            tab['p_'+str(k)]=p.q[:,k]
            tab['cost_'+str(k)]=cost[:,k]
        days.append(tab)
        for key,(q,count) in dist.items():
            c=q.argmax(1)
            u=t[KEYS+['phase','ref','pred']].copy()
            u=u.assign(contrast=key,increments=count,choice=c,confidence=q.max(1),
                errors=(c!=ref).astype(int),changed=(c!=p.pick).astype(int),mae=rows(cost,c),
                delta=rows(cost,c)-t.Main,brier=((q-np.eye(3)[ref])**2).sum(1),
                logloss=-np.log(np.maximum(1e-15,rows(q,ref))))
            predictions.append(u)
    detail=save(pd.concat(days,ignore_index=True),'evidence_days')
    save(detail[detail.history_changed|detail.error],'conflict_cases')
    allp=save(pd.concat(predictions,ignore_index=True),'evidence_controls')
    stats=[]
    for key,u in allp.groupby('contrast',sort=False):
        for phase,t in [('all',u),*u.groupby('phase')]:
            stats.append(dict(contrast=key,phase=phase,days=len(t),pairs=t.increments.mean(),
                errors=t.errors.sum(),changes=t.changed.sum(),mae=t.mae.mean(),delta=t.delta.mean(),
                brier=t.brier.mean(),logloss=t.logloss.mean()))
    a=save(stats,'evidence_summary')
    print(a[a.phase=='all'][['contrast','pairs','errors','changes','mae','brier','logloss']].round(4).to_string(index=False))
    h=[]
    for key,v in [('all',detail),('locked',detail[detail.history_invariant]),('movable',detail[~detail.history_invariant]),
             ('conflict',detail[detail.prior_disagrees]),('changed',detail[detail.history_changed]),
             ('switch',detail[detail.prev_observed_changed]),('stay',detail[~detail.prev_observed_changed])]:
        h.append(dict(group=key,n=len(v),errors=v.error.sum(),changed=v.history_changed.sum(),
               agree_independent=(v.ref==v.ref_without_history).sum(),median_last_p=v.prev_p.median(),
               max_tv_last=v.tv_last.max(),max_tv_prior=v.tv_prior.max(),max_tv_q=v.tv_posterior.max(),
               prior_gain=v.history_gain.mean(),hedge_gain=v.hedge_gain.mean(),
               prior_net_contribution=v.history_gain.sum()/len(detail),hedge_net_contribution=v.hedge_gain.sum()/len(detail)))
    print(save(h,'history_summary').round(6).to_string(index=False))
    calibration=[]
    bins=[0,.7,.9,.99,.999,1.01]
    for lo,hi in zip(bins,bins[1:]):
        s=detail[(detail.confidence>=lo)&(detail.confidence<hi)]
        calibration.append(dict(lower=lo,upper=min(1,hi),n=len(s),ambiguity=(1-s.confidence).sum(),
             errors=s.error.sum(),mae=s.Main.mean(),hedge_gain=s.hedge_gain.mean(),
             hedge_contribution=s.hedge_gain.sum()/len(detail),gains_gt_0_05=(s.hedge_gain>.05).sum(),
             losses_gt_0_05=(s.hedge_gain<-.05).sum()))
    save(calibration,'calibration')
    scale=[]
    for k,v in detail.groupby('ref'):
        for key in ('sd_x','sd_z','sd_day','sd_night'):
            r=v[key]
            scale.append(dict(state=k,measure=key,n=len(v),mean=r.mean(),sd=r.std(),cv=r.std()/r.mean(),
                  corr_abs_mean_logsd=corr(abs(v.z_mean),np.log(r)),
                  corr_dark_with_day=corr(v.sd_day,v.sd_night)))
    save(scale,'scale_effect')
    assert len(detail)==405 and not detail.duplicated(KEYS).any()

if __name__=='__main__':main()
