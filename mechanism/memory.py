"""Adequacy checks on retrospective measured-state counts, never on power targets."""
from panel import *
from process import FIT
from scipy.special import xlogy

def counts(k):
    """n replicates, 3 sites, D days -> replicate x site x lag-2 x lag-1 x today."""
    n,s,m=k.shape
    code=(np.arange(n*s).reshape(n,s,1)*27+9*k[:,:,:-2]+3*k[:,:,1:-1]+k[:,:,2:])
    return np.bincount(code.ravel(),minlength=n*s*27).reshape(n,s,3,3,3)

def ml(x):
    return xlogy(x,norm(x)).reshape(len(x),-1).sum(1)

def statistics(x):
    base=x.sum(2)
    pooled=base.sum(1)
    return dict(
        persistence=2*(ml(base)-ml(base.sum(2))),
        different_sites=2*(ml(base)-ml(pooled)),
        lag2_pooled=2*(ml(x.sum(1))-ml(pooled)),
        lag2_by_site=2*(ml(x)-ml(base)))

def sample(rng,t,initA,n):
    # Hold the initial day per site fixed. Shared draws only across null models.
    s,m=t.shape
    u=rng.random((m-1,n,s))
    out=np.empty((m,n,s),dtype=np.int8)
    out[0]=t[:,0]
    cdf=initA.cumsum(-1)
    for j in range(m-1):
        p=cdf[np.arange(s),out[j]]
        out[j+1]=(u[j]>=p[:,:,0]).astype(np.int8)+(u[j]>=p[:,:,1])
    return out.transpose(1,2,0)

def null_checks(t,reps=5000):
    raw=counts(t[None])
    pooled=raw.sum((0,1,2))
    matrix=norm(raw[0].sum(1))
    freq=norm(raw[0].sum((1,2)))
    nulls=dict(iid=np.repeat(freq[:,None,:],3,axis=1),
        pooled=np.tile(norm(pooled)[None],(3,1,1)),local=matrix)
    objectives=dict(persistence='iid',different_sites='pooled',lag2_pooled='pooled',lag2_by_site='local')
    rng=np.random.default_rng(SEED)
    observed=statistics(raw)
    rows=[]
    for name,A in nulls.items():
        sim=statistics(counts(sample(rng,t,A,reps)))
        for key,source in objectives.items():
            if source!=name:continue
            v=observed[key][0]
            rows.append(dict(comparison=key,null=name,lr=v,reps=reps,n_triples=raw.sum(),
                 simulated_median=np.median(sim[key]),simulated_p95=np.quantile(sim[key],.95),
                 exceedances=(sim[key]>=v-1e-10).sum(),
                 tail=(1+(sim[key]>=v-1e-10).sum())/(reps+1)))
    return rows

def distribution_shift(t):
    # Assess the fit to aggregate frequencies of triples on the later calendar.
    # No weather forecasts are made here, and no candidate's power is scored.
    early=counts(t[None,:,:FIT])[0]
    late=counts(t[None,:,FIT-2:])[0]
    pooled=norm(.2+early.sum((0,1)))
    by_site=norm(early.sum(1)+12*pooled)
    independence=norm(.2+early.sum((1,2)))
    site_second=norm(early+12*by_site[:,None,:,:])
    pooled_second=norm(early.sum(0)+12*pooled[None])
    rows=[]
    for name,model in [('site_iid',independence[:,None,None,:]),('pooled',pooled[None,None,:,:]),
            ('by_site',by_site[:,None,:,:]),('lag2_pooled',pooled_second[None]),
            ('lag2_by_site',site_second)]:
        for label,n in [('fit',early),('later',late)]:
            for site,j in [('all',slice(None)),('A',0),('B',1),('C',2)]:
                rows.append(dict(law=name,period=label,site=site,n=n[j].sum(),
                             cross_entropy=-(n*np.log(model))[j].sum()/n[j].sum()))
    return rows

def main():
    tab=read('observed_states')
    np.testing.assert_array_equal(tab.process_ref,tab.gmm_level_scale)
    k=tab.process_ref.values.reshape(3,-1).astype(int)
    assert k.shape==(3,365)
    rows=[]
    for period,t in [('fit',k[:,:FIT]),('later',k[:,FIT-2:]),('all',k)]:
        rows.extend([dict(period=period,**row) for row in null_checks(t)])
    print(save(rows,'memory_null').round(5).to_string(index=False))
    table=save(distribution_shift(k),'memory_frequency')
    print(table[table.period=='later'].pivot(index='law',columns='site',values='cross_entropy').round(5))

if __name__=='__main__':main()
