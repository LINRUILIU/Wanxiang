"""Conditional nMAE risk for the fixed public windows. No true outcomes during simulation."""
from fit import (np,pd,FOLDER,FAMILIES,CUTS,ProcessPoolExecutor,argparse,read_json,N,
                 NAMES,pv,gj,sky,KEYS,ASSESSED,load_data,prefix,STUDENT,make_input,panel,v2,cond,inverse)
from scipy.special import expit, softmax
from common import cases

REPS=4096
SEED=2452026
SOURCES=['process','v2_prob']


def issue(cut,data):
    train=prefix(data,cut)
    days=list(cases(data,cut,'dev'))
    pairs=[(h,f) for key,h,f,_ in days]
    keys=pd.DataFrame([key for key,h,f,_ in days],columns=KEYS)
    keys['offset']=np.tile(np.arange(7,32),3)
    assert len(keys)==75 and keys.cut.eq(cut).all()
    assert all(len(h)==672 and len(f)==96 and set(f)==set(pv.KNOWN)
               and h.time.min()>train.time.max() and h.time.max()<f.time.min()
               and h.site.eq(f.site.iloc[0]).all() for h,f in pairs)
    x=make_input(pairs)
    model=v2.fit(train)
    p=panel.forecast(model,x,panel.state_train(model,train).mean(0))
    with np.load(ASSESSED/'forecasts.npz',allow_pickle=False) as a:
        idx=pd.MultiIndex.from_arrays(a['keys'].T).get_indexer(pd.MultiIndex.from_frame(keys[KEYS].astype(str)))
        assert min(idx)>=0
        np.testing.assert_allclose(a['v2'][idx],p.pred,rtol=0,atol=1.e-10)
        np.testing.assert_allclose(a['q'][idx],p.q,rtol=0,atol=1.e-10)
    return keys,p


def distribution(settings,p,name):
    w=sky.recover(p.x.f,p.x.ft)
    z,_,bad=inverse(w['proxy'],np.ones_like(p.x.f,bool),np.zeros(p.n),settings['nwp'])
    assert bad.sum()==0
    means=[];cov=[];ll=[]
    for args in settings['families'][name]:
        t,c,o=args
        mu,K=gj.kernel(np.array(t),c,o)
        H,logdiag=gj.inverse(K[N:,N:])
        r=z-mu[N:]
        op=H@K[N:,:N]
        means.append(mu[:N]+r@op)
        cov.append(K[:N,:N]-K[:N,N:]@op)
        ll.append(-logdiag-.5*(r*(r@H)).sum(1))
    q=softmax(np.log(np.maximum(1e-300,p.prior))+np.column_stack(ll),axis=1)
    return np.stack(means,axis=1),np.stack(cov),q


def stats(power,base,labels,fallback):
    """Minimum empirical loss and independent-half evaluation on the same cases.

    The first has a downward bias and the second an upward bias for the
    model-based Bayes risk. Neither endpoint is a statistical confidence limit.
    """
    n=power.shape[0]
    h=n//2
    assert n==2*h
    def loss(y,mu):return np.abs(y-mu).sum(axis=-1)*(100./N)
    half0=np.median(power[:h],axis=0)
    half1=np.median(power[h:],axis=0)
    median=np.median(power,axis=0)
    low=loss(power,median)
    high=np.r_[loss(power[:h],half1),loss(power[h:],half0)]
    ref=loss(power,base)
    if labels.min()==labels.max():
        oracle_lo=low.mean()
        oracle_hi=high.mean()
    else:
        oracle_lo=0.;oracle_hi=0.
        for k in range(3):
            choose=labels==k
            if not np.any(choose):continue
            both=power[choose]
            a,b=power[:h][choose[:h]],power[h:][choose[h:]]
            oracle_lo+=loss(both,np.median(both,axis=0)).sum()/n
            ma=np.median(a,axis=0) if len(a) else fallback[k]
            mb=np.median(b,axis=0) if len(b) else fallback[k]
            oracle_hi+=(loss(b,ma).sum()+loss(a,mb).sum())/n
    assert oracle_lo<=low.mean()+1.e-10 and low.mean()<=high.mean()+1.e-10
    assert low.mean()<=ref.mean()+1.e-10
    stat=dict(sim_v2=ref.mean(),train_opt=low.mean(),independent=high.mean(),
              oracle_train=oracle_lo,oracle_independent=oracle_hi,
              sim_var=ref.var(ddof=1),paired_mc_var=(ref-high).var(ddof=1)/n)
    return stat,median


def simulate_fold(cut):
    settings=read_json(FOLDER/'parameters.json')[str(cut)]
    assert settings['nuisance']['train_days']==cut
    keys,p=issue(cut,load_data(365))
    x=p.x
    wt=sky.recover(x.f,x.ft)
    nu=settings['nuisance']
    A,B,amp=settings['actual']
    solar=wt['env']*(1+amp*(wt['length'][:,None]-48)/8.4)
    bg=(x.ft-wt['proxy']).mean(1)
    cold=np.stack([cond.climate(np.full(p.n,k,int),x.s,wt['length'],bg)@nu['climate']
              for k in range(3)],axis=1)
    params={name:distribution(settings,p,name) for name in FAMILIES}
    table=[]; issued=[]
    for j in range(p.n):
        rng=np.random.default_rng([SEED,cut,j])
        site=x.s[j]
        use=np.flatnonzero(solar[j]>0)
        assert not p.pred[j,solar[j]==0].any()
        ss=np.ix_(use,use)
        uniform=rng.random(REPS)
        latent=rng.standard_normal((REPS,len(use)))
        coef0,coef1,coef2=nu['power'][site]
        temp_chol=np.linalg.cholesky(nu['thermal_ar']**np.abs(use[:,None]-use))
        temp=(sky.TEMP_CYCLE[use]+nu['bg_sd']*rng.standard_normal((REPS,1))
                +nu['thermal_sd']*(rng.standard_normal(latent.shape)@temp_chol.T))
        mult=1+nu['gain_sd']*rng.standard_normal((REPS,1))+nu['point_sd']*rng.standard_normal(latent.shape)
        for name,(means,covs,posterior) in params.items():
            last=None
            for source,q in zip(SOURCES,(posterior[j],p.q[j])):
                labels=np.searchsorted(np.cumsum(q)[:-1],uniform)
                if last is None or not np.array_equal(labels,last):
                    power=np.empty_like(latent)
                    for k in np.unique(labels):
                        ids=np.flatnonzero(labels==k)
                        L=np.linalg.cholesky(covs[k][ss])
                        r=means[j,k,use]+latent[ids]@L.T
                        tr=(A+(B-A)*expit(r))*.001
                        g=solar[j,use]*tr
                        t=cold[j,k]+temp[ids]+nu['thermal']*tr
                        power[ids]=np.clip(g*(coef0+coef1*t+coef2*g)*mult[ids],0.,1.)
                    stats0,med=stats(power,p.pred[j,use],labels,p.powers[j][:,use])
                    last=labels
                out=np.zeros(N)
                out[use]=med
                issued.append(out)
                table.append(dict(**keys.iloc[j].to_dict(),model=name,source=source,weather=NAMES[p.pick[j]],
                              q_rain=q[0],q_cloud=q[1],q_clear=q[2],expected_miss=1-q[p.pick[j]],
                              **stats0))
    print('Simulated',cut,flush=True)
    return pd.DataFrame(table),np.stack(issued)


def estimate(jobs):
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        batches=list(pool.map(simulate_fold,CUTS))
    df=pd.concat([t for t,_ in batches],ignore_index=True)
    med=np.concatenate([a for _,a in batches],axis=0)
    assert len(df)==len(med)==675*len(SOURCES)*len(FAMILIES)
    pv.save(df,'simulations',FOLDER)
    np.save(FOLDER/'medians.npy',med,allow_pickle=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=4)
    estimate(parser.parse_args().jobs)
