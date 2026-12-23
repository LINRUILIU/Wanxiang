"""Uncertainty in the inferred day component versus the observable daily mean."""
from base import *
from day_memory import projections,parameters_for
from structure import fields,quantities
import gaussian as gj

KEYS0=['sd_day_actual','sd_day_nwp','day_corr','day_slope','day_innovation_sd','fast_sd',
       'slow_sd','other_sd','ratio','phi','psi','dy','dz','cd','cd_minus_dy',
       'day_share','fast_share','slow_share','level_explained','day_explained',
       'raw_difference_explained','fixed_point_r2','sd_level_given','fast_residual_share']


def derived(theta,c,o,h):
    p=fields(theta,c,o)
    q=quantities(theta,c,o,h)
    combined=dict(**p,**q,cd_minus_dy=p['cd']-p['dy'])
    return np.array([combined.get(k,np.nan) for k in KEYS0])


def influence(d,model):
    """Block multiplier intervals via the likelihood's influence function.

    Reweight contiguous dates at the fitted optimum. H^-1 times the block
    score perturbation is the first-order re-fit. Hold calendars, weather
    labels and the transformation fixed. This is an uncertainty diagnostic.
    """
    idx=d.k==1
    y,z,h=d.a[idx],d.z[idx],d.mask[idx]
    group=gj.blocks(y,z,h)
    t,c,o=parameters_for(model)[1]
    _,_,free=gj.spec(y,z,h,d.ta[1],d.tz[1],c,o)
    sum_score,grad=gj.likelihood(t,group,c,o)
    daily,scores=gj.likelihood(t,group,c,o,per_day=True)
    np.testing.assert_allclose(scores.sum(0),grad,atol=1e-6,rtol=0)
    np.testing.assert_allclose(daily.sum(),sum_score,atol=1e-6,rtol=0)
    columns=[];D=[]
    for j in free:
        u=np.eye(len(t))[j]*1.e-4
        steps=[gj.likelihood(t+s*u,group,c,o)[1][free] for s in [-1,1]]
        columns.append((steps[1]-steps[0])/2.e-4)
        D.append((derived(t+u,c,o,h)-derived(t-u,c,o,h))/2.e-4)
    H=np.stack(columns,axis=1)
    assert np.max(abs(H-H.T))<.005 and np.linalg.eigvalsh(H).min()>0
    offset=np.zeros((365,len(free)))
    np.add.at(offset,d.day[idx]-1,scores[:,free])
    dtheta=-np.linalg.solve(H,offset.T).T
    estimate=derived(t,c,o,h)
    D=np.stack(D)
    out=[]
    for length in [1,7,14]:
        W=circular_weights(365,length,10000,np.random.default_rng(RNG_SEED))
        delta=((W-1)@dtheta)@D
        for j,name in enumerate(KEYS0):
            if not np.isfinite(estimate[j]):continue
            q=delta[:,j]
            low,high=interval(q+estimate[j])
            out.append(dict(model=model,block=length,metric=name,estimate=estimate[j],
                     se=q.std(),lower=low,upper=high))
    return out


def gls(d,model):
    """A second recovery using daily generalized least squares (flat day prior).

    B maps standardized day shocks to Y and Z levels. The conditional day
    measurement noise in the unshrunk GLS estimate has covariance
    B @ (M^-1-I) @ B.T. Subtract this noise from the across-day covariance.
    """
    models=parameters_for(model)
    P,M,e,g=projections(d,models)
    rows=[]
    for k in range(3):
        p=gj.decode(*models[k])
        B=np.linalg.cholesky(np.array([[p['dy'],p['cd']],[p['cd'],p['dz']]]))
        ix=d.k==k
        inv=np.linalg.inv(M[ix])
        v=(B@(inv-np.eye(2)))@B.T
        q=np.einsum('nij,nj->ni',inv,P[ix])@B.T
        for tag,mask in group_masks(d.day[ix]):
            total=np.cov(q[mask].T)
            noise=v[mask].mean(0)
            s=total-noise
            rows.append(dict(model=model,weather=NAMES[k],period=tag,n=mask.sum(),
                  var_y=total[0,0],var_z=total[1,1],cov=total[0,1],
                  sampling_y=noise[0,0],sampling_z=noise[1,1],sampling_cov=noise[0,1],
                  net_y=s[0,0],net_z=s[1,1],net_cov=s[0,1],net_corr=s[0,1]/np.sqrt(s[0,0]*s[1,1]),
                  measurement_fraction=noise[0,0]/total[0,0]))
    return rows


def contrast(d,model,sim_n=10000):
    """Check whether different half-year day correlations require a changed generator."""
    i=d.k==1
    t,c,o=parameters_for(model)[1]
    mu,K=gj.kernel(t,c,o)
    h=d.mask[i]
    w=h/h.sum(1)[:,None]
    f=np.ones(N)/N
    cov=np.zeros((len(h),2,2))
    cov[:,0,0]=(w*(w@K[:N,:N])).sum(1)
    cov[:,1,1]=f@K[N:,N:]@f
    cov[:,0,1]=cov[:,1,0]=w@K[:N,N:]@f
    L=np.linalg.cholesky(cov)
    rng=np.random.default_rng(RNG_SEED+73)
    observed=np.stack([mean(d.a[i],h),d.z[i].mean(1)],axis=1)
    def measures(p):
        x=p[:,:,0];z=p[:,:,1]
        early=d.day[i]<=START
        def moments(m):
            u=x[:,m];v=z[:,m]
            cr=((u-u.mean(1,keepdims=True))*(v-v.mean(1,keepdims=True))).mean(1)
            return np.stack([u.mean(1),v.mean(1),u.std(1),v.std(1),cr,cr/(u.std(1)*v.std(1))],axis=1)
        return moments(early),moments(~early)
    first,last=measures(observed[None])
    values=[]
    for j in range(0,sim_n,250):
        x=rng.standard_normal((min(250,sim_n-j),len(h),2))
        x=np.einsum('nij,bnj->bni',L,x)+t[:2]
        a,b=measures(x)
        values.append(b-a)
    stats=np.concatenate(values)
    row=[]
    for j,name in enumerate(['mean_y','mean_z','sd_y','sd_z','cov','corr']):
        delta=last[0,j]-first[0,j]
        vals=stats[:,j]
        low,high=interval(vals)
        row.append(dict(model=model,measure=name,early=first[0,j],later=last[0,j],change=delta,
                 simulated_change=vals.mean(),lower=low,upper=high,
                 p=(1+(abs(vals-vals.mean())>=abs(delta-vals.mean())).sum())/(sim_n+1)))
    return row


def main():
    d=descriptive()
    u=[];v=[];c=[]
    for name in ('shared_general','smooth_general','shared_additive','pooled_general'):
        if name!='pooled_general':u.extend(influence(d,name))
        v.extend(gls(d,name))
        c.extend(contrast(d,name))
    u=save(u,'allocation_intervals')
    save(v,'gls_check')
    vs=save(c,'season_check')
    print(u[(u.block==7)&(u.model=='shared_general')].round(4).to_string(index=False))
    print(vs[vs.model=='shared_general'].round(4).to_string(index=False))


if __name__=='__main__':main()
