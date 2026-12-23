"""Paired stochastic structure, alignment controls and bounded-response experiments."""
from observed import parameters,transformed
from process import *
from paired import circular_weights
from scipy.special import expit

def sumstats(y,x,mask):
    def s(a):return (a*mask).sum(1)
    return np.array([mask.sum(1),s(y),s(x),s(y*x),s(y*y),s(x*x)]).T

def stats(v):
    n,a,b,c,d,e=np.moveaxis(v,-1,0)
    cov=c-a*b/n
    s2y=d-a*a/n
    s2x=e-b*b/n
    return np.stack([cov/np.sqrt(s2y*s2x),cov/s2x,cov/s2y],axis=-1)

def variables(u,r,m):
    y=weighted_mean(u,m)
    x=weighted_mean(r,m)
    d=m[:,1:]&m[:,:-1]
    return {'day':(y[:,None],r.mean(1,keepdims=True),np.ones((len(y),1),bool)),
            'daylight':(y[:,None],x[:,None],np.ones((len(y),1),bool)),
            'within':(u-y[:,None],r-x[:,None],m),
            'step':(np.diff(u,axis=1),np.diff(r,axis=1),d)}

def paired_estimates(a,z,h,k,day,site):
    rows=[];lags=[]
    rng=np.random.default_rng(SEED)
    for period,sub in [('fit',day<=FIT),('later',day>FIT)]:
        n=len(np.unique(day[sub]))
        w=circular_weights(n,7,3000,rng)
        for j in range(3):
            ix=sub&(k==j)
            u,r,m=a[ix],z[ix],h[ix]
            d=day[ix]-day[sub].min()
            for key,(Y,X,M) in variables(u,r,m).items():
                st=sumstats(Y,X,M)
                v=stats(st.sum(0))
                agg=np.zeros((n,6))
                np.add.at(agg,d,st)
                b=stats(w@agg)
                l,high=np.quantile(b,[.025,.975],axis=0)
                rows.append(dict(period=period,state=j,measure=key,n=ix.sum(),
                     correlation=v[0],lo=l[0],hi=high[0],r_squared=v[0]**2,
                     actual_on_nwp=v[1],slope_lo=l[1],slope_hi=high[1],
                     nwp_on_actual=v[2],reverse_lo=l[2],reverse_hi=high[2]))
            du=np.diff(u,axis=1)
            dz=np.diff(r,axis=1)
            valid=m[:,1:]&m[:,:-1]
            # All lags use exactly the same daylight windows; no circular shift.
            assert not np.any(valid[:,:16]) and not np.any(valid[:,-16:])
            for shift in [-16,-8,-4,-2,-1,0,1,2,4,8,16]:
                v=stats(sumstats(du,np.roll(dz,-shift,axis=1),valid).sum(0))
                lags.append(dict(period=period,state=j,offset=shift,r=v[0],slope=v[1]))
            # Wrong forecast day at same site and state: shuffled intact paths.
            null=[]
            s=site[ix]
            for _ in range(399):
                idx=np.arange(len(u))
                for b in 'ABC':
                    subset=idx[s==b]
                    idx[s==b]=np.roll(subset,rng.integers(1,len(subset)))
                null.append(stats(sumstats(du,dz[idx],valid).sum(0))[0])
            rows[-1]['shuffled_lo'],rows[-1]['shuffled_hi']=np.quantile(null,[.025,.975])
    v=save(rows,'joint_estimates')
    save(lags,'time_offsets')
    return v

def saturation(a,h,k,day,theta):
    # A deterministic Gaussian integral and a paired intervention using the same
    # normalized empirical draws. This is on the 0-1 transmission scale.
    x,w=np.polynomial.legendre.leggauss(160)
    x=5*(x+1)
    w=5*w*np.exp(-x*x/2)/np.sqrt(2*np.pi)
    mu=theta[:,0];sigma=np.linalg.norm(theta[:,1:3],axis=1)
    norm=(a-mu[k,None])/sigma[k,None]
    records=[]
    for j in range(3):
        for m in range(3):
            loc=mu[j];scale=sigma[m]
            model=w@(expit(loc+scale*x)-expit(loc-scale*x))
            value=np.abs(expit(loc+scale*norm)-expit(loc))
            row=dict(center_state=j,scale_state=m,loc=loc,sd=scale,
                derivative=expit(loc)*(1-expit(loc)),theory=model)
            for tag,ix in [('fit',day<=FIT),('later',day>FIT)]:
                row[tag+'_pooled']=value[ix][h[ix]].mean()
                same=ix&(k==m)
                row[tag+'_same_scale']=value[same][h[same]].mean()
            records.append(row)
    s=save(records,'saturation')
    print(s.pivot(index='center_state',columns='scale_state',values='theory').round(4))
    attribution=[]
    score=s.pivot(index='center_state',columns='scale_state',values='theory').values
    for j in (0,2):
        delta=score[1,1]-score[j,j]
        center=.5*(score[1,j]-score[j,j]+score[1,1]-score[j,1])
        attribution.append(dict(from_state=j,to_state=1,gap=delta,center=center,scale=delta-center,
               center_share=center/delta))
    save(attribution,'saturation_parts')

def fit_kernel(y,f,m,theta_y,theta_f):
    """One possible cross covariance, not an identified physical generator.

    Cov(Y_i,F_j)=C_day + beta*K_f(i,j), where K_f is NWP's stationary AR term.
    Estimate beta with same-day centered observations. Centering cancels both
    intercepts; subtract the finite averaging-window effect to estimate C_day.
    """
    my,sy,ay,ry=theta_y
    mf,sf,af,rf=theta_f
    lag=np.abs(np.arange(N)[:,None]-np.arange(N))
    kf=af**2*rf**lag
    ky=ay**2*ry**lag
    obs=variables(y,f,m)
    beta=stats(sumstats(*obs['within']).sum(0))[1]
    ym=weighted_mean(y,m)
    cov=np.cov(ym,f.mean(1),ddof=0)[0,1]
    c=cov-beta*weighted_mean(kf.mean(1)[None,:],m).mean()
    cross=c+beta*kf
    kernel_y=sy**2+ky
    kernel_f=sf**2+kf
    conditional=kernel_y-cross@np.linalg.solve(kernel_f,cross.T)
    res=ky-beta**2*kf
    assert c**2<sy**2*sf**2 and np.linalg.eigvalsh(res).min()>0
    assert np.linalg.eigvalsh(conditional).min()>0
    return dict(beta=beta,c=c,kf=kf,ky=ky,res=res,conditional=conditional)

def simulate(theta_y,theta_f,fit,rng,n=5000):
    my,sy,ay,ry=theta_y
    mf,sf,af,rf=theta_f
    c=fit['c']
    b=fit['beta']
    f0=sf*rng.normal(size=(n,1))
    y0=c/sf**2*f0+np.sqrt(sy**2-c**2/sf**2)*rng.normal(size=(n,1))
    vf=rng.normal(size=(n,N))@np.linalg.cholesky(fit['kf']).T
    vy=b*vf+rng.normal(size=(n,N))@np.linalg.cholesky(fit['res']).T
    return my+y0+vy,mf+f0+vf

def compare(y,z,h,k,day,th_y,th_z):
    rng=np.random.default_rng(SEED)
    rows=[];params=[];slopes=[]
    for j in range(3):
        i=(day<=FIT)&(k==j)
        later=(day>FIT)&(k==j)
        fit=fit_kernel(y[i],z[i],h[i],th_y[j],th_z[j])
        mu,sy,ay,ry=th_y[j]
        f0,sf,af,rf=th_z[j]
        b=fit['beta'];c=fit['c']
        # Posterior mean of an AR(1) random intercept uses endpoints as well.
        den=2+(N-2)*(1-rf)
        shrink=(den*sf**2)/(den*sf**2+(1+rf)*af**2)
        b0=c/sf**2
        coeff_mean=b+(b0-b)*shrink
        coeff_edge=(b0-b)*shrink*rf/den
        op=(c+b*fit['kf'])@np.linalg.inv(sf**2+fit['kf'])
        shortcut=b*np.eye(N)+np.full((N,N),(coeff_mean-b-2*coeff_edge)/N)
        shortcut[:,[0,-1]]+=coeff_edge
        np.testing.assert_allclose(op,shortcut,atol=1e-10)
        params.append(dict(state=j,day_cov=c,day_slope=b0,within_slope=b,
            day_corr=c/(sy*sf),ar_corr=b*af/ay,shared_ar_fraction=(b*af/ay)**2,
            conditional_reduction=1-fit['conditional'].diagonal().mean()/(sy**2+ay**2),
            beta_mean=coeff_mean,beta_endpoint=coeff_edge,shrink=shrink,
            min_eigenvalue=np.linalg.eigvalsh(fit['conditional']).min()))
        a,f=simulate(th_y[j],th_z[j],fit,rng)
        mask=h[rng.choice(np.flatnonzero(later),len(f))]
        for name,u,r,m in [('fit',y[i],z[i],h[i]),('synthetic',a,f,mask),
                          ('later',y[later],z[later],h[later]),('decoupled',a,np.roll(f,1,axis=0),mask)]:
            measures=variables(u,r,m)
            row=dict(period=name,state=j,n=len(r))
            for key,parts in measures.items():
                value=stats(sumstats(*parts).sum(0))
                row['corr_'+key]=value[0]
                row['slope_'+key]=value[1]
            rows.append(row)
            for lag in (1,2,4,8,12,16,24,32):
                v=m[:,lag:]&m[:,:-lag]
                st=stats(sumstats(u[:,lag:]-u[:,:-lag],r[:,lag:]-r[:,:-lag],v).sum(0))
                slopes.append(dict(period=name,state=j,lag=lag,r=st[0],beta=st[1],reverse=st[2]))
    save(slopes,'joint_lags')
    print(save(params,'kernel').round(4).to_string(index=False))
    out=save(rows,'joint_check')
    print(out[['period','state','corr_day','corr_within','corr_step','slope_step']].round(4).to_string(index=False))

def main():
    d,f,ft,g,t,y,w,lab,day,post,k=data()
    b=read('observed_states')
    assert np.all(lab.date==b.date) and np.all(lab.site==b.site)
    k=b.process_ref.values
    field=transformed(w,g)
    a,h,theta=field['actual']
    z,_,pred=field['nwp']
    v=paired_estimates(a,z,h,k,day,sites(d))
    print(v[(v.period=='later')&(v.measure!='daylight')].round(4).to_string(index=False))
    saturation(a,h,k,day,theta)
    compare(a,z,h,k,day,theta,pred)

if __name__=='__main__':main()
