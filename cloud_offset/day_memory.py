"""Estimate within-weather memory without treating fitted day means as truth.

Y and Z are observed after transformation. Standard normal day factors u and v
enter as Y <- a*u, Z <- b*u+c*v. Given a day's paired measurements W, define
P = E[[u,v]|W] = B' K^-1 (W-mu). M = Var(P) = B' K^-1 B. Conditional on
the true factors, E[P|u,v] = M [u,v]. This separates measurement attenuation
from cross-day persistence. For a single active standardized AR(1) factor i,
E[P_ti P_(t-1)i] = M_tii M_(t-1)ii rho.
"""
from base import *
from structure import THETA
import gaussian as gj
from scipy.signal import lfilter
from scipy.stats import skew,kurtosis

PRIMARY='pooled_general'
NULL_REPS=10000
POWER_REPS=4000
LABELS=['actual_day','nwp_extra']


def parameters_for(key,phase='all'):
    table=load('model_parameters')
    params=table.loc[(table.model==key)&(table.period==phase)].sort_values('state')
    assert len(params)==3
    return [(r[THETA].to_numpy(float),r.curve,r.offset) for _,r in params.iterrows()]


def projections(d,models):
    means=np.zeros((len(d.k),2))
    info=np.zeros((len(d.k),2,2))
    errors=np.zeros(len(d.k))
    g_level=np.zeros(len(d.k))
    for j,(t,c,o) in enumerate(models):
        idx=np.flatnonzero(d.k==j)
        mu,K=gj.kernel(t,c,o)
        p=gj.decode(t,c,o)
        a=np.sqrt(p['dy'])
        b=p['cd']/a
        e=np.sqrt(p['dz']-b*b)
        B=np.repeat(np.array([[a,0.],[b,e]]),N,axis=0)
        panel0=gj.blocks(d.a[idx],d.z[idx],d.mask[idx])
        for group in panel0:
            ix=idx[group.ix]
            pos=group.pos
            W=B[pos]
            op=np.linalg.solve(K[np.ix_(pos,pos)],W)
            means[ix]=(group.x-mu[pos])@op
            info[ix]=W.T@op
        O=np.linalg.solve(K[N:,N:],K[N:,:N])
        H=K[:N,:N]-K[:N,N:]@O
        predicted=mu[:N]+(d.z[idx]-mu[N:])@O
        h=d.mask[idx]/d.mask[idx].sum(1)[:,None]
        err=((d.a[idx]-predicted)*h).sum(1)
        errors[idx]=err/np.sqrt((h*(h@H)).sum(1))
        g_level[idx]=(h*d.a[idx]).sum(1)-p['mu_y']
    assert np.linalg.eigvalsh(info).min()>0 and np.linalg.eigvalsh(info).max()<1
    return means,info,errors,g_level


def center(x,k):
    y=x.copy()
    for j in range(3):
        idx=k==j
        y[:,idx,:]-=y[:,idx,:].mean(1,keepdims=True)
    return y


def pairs(d,lag,subset):
    ix=d.day>lag
    if subset!='all':ix&=d.k==1
    if subset=='both':ix&=np.roll(d.k,lag)==1
    t=np.flatnonzero(ix)
    assert np.all(d.site[t]==d.site[t-lag])
    return t,t-lag


def score(P,I,ids):
    a,b=ids
    scale=(I[a]*I[b]).sum(0)
    u=(P[:,a]*P[:,b]).sum(1)
    return u/scale,u/np.sqrt(scale)


def null_test(d,key,post,M,reps,rng):
    I=np.diagonal(M,axis1=1,axis2=2)
    L=np.linalg.cholesky(M)
    summaries=[]
    raw=center(post[None],d.k)
    for subset in ('cloud','both','all'):
        ids=[pairs(d,j,subset) for j in range(1,8)]
        estimates=np.stack([score(raw,I,p)[0][0] for p in ids])
        zobs=np.stack([score(raw,I,p)[1][0] for p in ids])
        draws=[]
        for start in range(0,reps,250):
            x=rng.standard_normal((min(250,reps-start),len(d.k),2))
            z=center(np.einsum('nij,bnj->bni',L,x),d.k)
            draws.append(np.stack([score(z,I,p)[1] for p in ids],axis=1))
        stats=np.concatenate(draws)
        mx=np.abs(stats).max((1,2))
        for j,(a,b) in enumerate(ids):
            for r,label in enumerate(LABELS):
                null=stats[:,j,r]
                z=abs(zobs[j,r])
                se=1/np.sqrt((I[a,r]*I[b,r]).sum())
                est=estimates[j,r]
                q=interval(null)
                summaries.append(dict(model=key,scope=subset,channel=label,lag=j+1,n=len(a),
                 observed_corr=corr(raw[0,a,r],raw[0,b,r]),local_rho=est,null_se=se,
                 approx_low=est-se*q[1],approx_high=est-se*q[0],
                 p=(1+(np.abs(null)>=z).sum())/(1+reps),
                 family_p=(1+(mx>=z).sum())/(1+reps),critical=np.quantile(np.abs(null),.95),
                 family_critical=np.quantile(mx,.95)))
    return summaries


def sensitivity(d,M,summary):
    """Simulate one factor at a time. Use exact marginals of posterior projections."""
    reps=POWER_REPS
    output=[]
    for r,label in enumerate(LABELS):
        I=M[:,r,r]
        scale=np.sqrt(I*(1-I))
        for rho in [0.,.05,.10,.15,.20,.25,.30,.40,.50]:
            bins={'cloud':[],'both':[],'all':[]}
            rng=np.random.default_rng(RNG_SEED+911+r)
            for start in range(0,reps,250):
                n=min(reps-start,250)
                e=rng.standard_normal((n,3,365))
                e[:,:,1:]*=np.sqrt(1-rho*rho)
                u=lfilter([1.],[1.,-rho],e,axis=-1).reshape(n,-1)
                p=I*u+scale*rng.standard_normal(u.shape)
                p=center(p[:,:,None],d.k)
                for tag in bins:
                    _,z=score(p,I[:,None],pairs(d,1,tag))
                    bins[tag].extend(z[:,0])
            for tag,data in bins.items():
                row=summary[(summary.scope==tag)&(summary.channel==label)&(summary.lag==1)].iloc[0]
                z=np.abs(data)
                output.append(dict(scope=tag,channel=label,rho=rho,repetitions=reps,
                                   power=(z>row.critical).mean(),family_power=(z>row.family_critical).mean(),
                                   mean_rho=np.mean(data)*row.null_se))
    return output


def correlations(d,e,level):
    """Check raw and weather-adjusted persistence, including the no-offset forecast residual."""
    series={'raw':mean(d.a,d.mask),'state_centered':level,'innovation':e}
    rows=[]
    for key,x in series.items():
        for subset in ('all','cloud','both'):
            for lag in range(1,8):
                a,b=pairs(d,lag,subset)
                rows.append(dict(series=key,scope=subset,lag=lag,n=len(a),r=corr(x[a],x[b])))
            idx=np.flatnonzero(d.day>=8)
            if subset=='cloud':idx=idx[d.k[idx]==1]
            if subset=='both':continue
            h=idx[:,None]-np.arange(1,8)
            rows.append(dict(series=key,scope=subset,lag='mean7',n=len(idx),r=corr(x[idx],x[h].mean(1))))
    return rows


def main():
    d=descriptive()
    tables=[];normal=[]
    for model in [PRIMARY,'shared_general','pooled_additive','smooth_general']:
        post,M,e,level=projections(d,parameters_for(model))
        rng=np.random.default_rng(RNG_SEED+32)
        tab=null_test(d,model,post,M,NULL_REPS if model==PRIMARY else 2500,rng)
        tables.extend(tab)
        if model==PRIMARY:
            u=d.meta[['site','date','process_ref']].copy()
            u['weather']=np.array(NAMES)[d.k]
            u['std_innovation']=e
            u['level']=level
            for j,key in enumerate(LABELS):
                u[key+'_posterior']=post[:,j]
                u[key+'_reliability']=M[:,j,j]
                u[key+'_z']=post[:,j]/np.sqrt(M[:,j,j])
            u['info_cross']=M[:,0,1]
            save(u,'posterior_days')
            save(correlations(d,e,level),'memory_raw')
            p=save(sensitivity(d,M,pd.DataFrame(tab)),'memory_power')
            print(p[(p.scope=='cloud')&(p.channel==LABELS[0])].round(3).to_string(index=False))
        for j in range(3):
            ix=d.k==j
            for name,x in [('innovation',e),('actual_day',post[:,0]/np.sqrt(M[:,0,0])),
                           ('nwp_extra',post[:,1]/np.sqrt(M[:,1,1]))]:
                a=x[ix]
                normal.append(dict(model=model,channel=name,weather=NAMES[j],n=len(a),
                        mean=a.mean(),sd=a.std(),skew=skew(a),excess=kurtosis(a),
                        outside_95=(abs(a)>1.96).mean(),max_abs=abs(a).max()))
    save(normal,'memory_distribution')
    out=save(tables,'memory_tests')
    print(out[(out.model==PRIMARY)&(out.lag==1)].round(4).to_string(index=False))


if __name__=='__main__':main()
