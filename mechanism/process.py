"""Estimate an explanatory bounded stochastic model from the first 205 days.

We work only with public fields. A shared state selects the daily mean, day random
effect and AR(1) parameters. Two independent fits, one to NWP, one to measured
data. A parametric approximation is not evidence of the teacher's implementation.
"""
from panel import *
from scipy.optimize import minimize
from scipy.stats import skew,kurtosis

FIT=205

def data():
    d,f,ft,g,t,y,w,tab=full_arrays()
    day=np.tile(np.arange(1,366),3)
    m=v2.fit(prefix(d,FIT))
    state=m[1][0]
    A,pi=state[-2:]
    e=state_emission(m,g,t).reshape(3,-1,3)
    post=v2._filter(e,A,pi).reshape(-1,3)
    q=post.argmax(1)
    return d,f,ft,g,t,y,w,tab,day,post,q

def measured_field(w,g):
    env=w['env']
    return g/np.maximum(1e-7,env),env>.04,(w['length']-48)/8.4

def get_fields(w,g):
    return {'actual': measured_field(w,g),
            'nwp':(w['proxy'],np.ones(g.shape,bool),np.zeros(len(g)))}

def inverse(values,mask,v,par):
    low,high,amp=par
    scale=1+amp*v
    y=values/scale[:,None]
    prob=(y-low)/(high-low)
    bad=((prob<=0)|(prob>=1))&mask
    prob=np.clip(prob,1.e-6,1-1.e-6)
    z=np.where(mask,np.log(prob)-np.log1p(-prob),0)
    lj= -np.log((high-low)*scale[:,None]*prob*(1-prob))
    return z,(lj*mask).sum(1),bad.sum(1)

def sufficient(z,mask):
    n=mask.sum(1)
    assert (n>=2).all() and ((mask[:,1:]&mask[:,:-1]).sum(1)==n-1).all()
    a=np.arange(len(z))
    first=z[a,mask.argmax(1)]
    last=z[a,95-mask[:,::-1].argmax(1)]
    z=z*mask
    return np.stack((n,z.sum(1),np.square(z).sum(1),first+last,
            first**2+last**2,(z[:,1:]*z[:,:-1]).sum(1)),axis=-1)

def nll(t,theta):
    """Negative likelihood under a random intercept + stationary Gaussian AR(1).

    Use the AR(1) precision matrix, then integrate the random intercept exactly.
    theta=(mu, daily standard deviation, stationary AR standard deviation, rho).
    This function gives one score per day in the transformed scale.
    """
    n,total,sq,sides,side_sq,prod=t.T
    mu,day,ar,rho=np.moveaxis(theta,-1,0)
    v=ar**2
    var=day**2
    inv=1/(v*(1-rho**2))
    q0=inv*((1+rho**2)*sq-rho**2*side_sq-2*rho*prod)
    q1=inv*((1-rho)**2*total+rho*(1-rho)*sides)
    q2=inv*((1-rho)**2*n+2*rho*(1-rho))
    residual=q0-2*mu*q1+mu**2*q2-var*(q1-mu*q2)**2/(1+var*q2)
    logdet=n*np.log(v)+(n-1)*np.log1p(-rho**2)+np.log1p(var*q2)
    return .5*(n*np.log(2*np.pi)+logdet+residual)

def starting(z,m,k):
    means=weighted_mean(z,m)
    st=[]
    for j in range(3):
        a=k==j
        var=np.mean(np.square(z[a]-means[a,None])[m[a]])
        vv=np.diff(z[a],axis=1)[m[a,1:]&m[a,:-1]].var()
        st.append([means[a].mean(),means[a].std()*.85,np.sqrt(1.3*var),
                  np.clip(1-vv/(2*1.3*var),.25,.98)])
    return np.array(st)

def fit_field(values,mask,v,k,key):
    """Joint fit including the transform Jacobian. The parameters are effective scales."""
    init=np.array([102.,811.,.21] if key=='actual' else [.57,3.57,0.])
    init_z,_,bad=inverse(values,mask,v,init)
    assert bad.sum()==0
    start=starting(init_z,mask,k)
    width=init[1]-init[0]
    adjust=np.array([.015*width,.006*width,.01])
    bounds=[(-5.,5.),(-5.,5.),(-3.,3.) if key=='actual' else (0.,0.)]+[(-8.,8.),(.01,4.),(.02,3.5),(.05,.995)]*3
    def unpack(x):
        return init+adjust*x[:3],x[3:].reshape(3,4)
    def objective(x):
        params,theta=unpack(x)
        z,jac,bad=inverse(values,mask,v,params)
        if bad.sum():return 1e9+bad.sum()
        return np.sum(nll(sufficient(z,mask),theta[k])-jac)/mask.sum()
    # Nelder-free line search: avoid trials beyond a fitted endpoint by using
    # an adaptive parameterization of the distance to each sample extreme.
    b=bounds
    mins=np.min(np.where(mask,values,np.inf),axis=1)
    maxs=np.max(np.where(mask,values,-np.inf),axis=1)
    def gap(x):
        s=1+v*(init[2]+adjust[2]*x[2])
        lo,hi=(mins/s).min(),(maxs/s).max()
        return lo,hi
    x0=np.r_[np.zeros(3),start.reshape(-1)]
    a,c=gap(x0)
    gaps=np.array([a-init[0],init[1]-c])
    def change(x):
        l,h=gap(x)
        q=x.copy()
        q[0]=(l-gaps[0]*np.exp(x[0])-init[0])/adjust[0]
        q[1]=(h+gaps[1]*np.exp(x[1])-init[1])/adjust[1]
        return q
    opt=minimize(lambda p:objective(change(p)),x0,method='L-BFGS-B',bounds=b,
                 options=dict(ftol=1e-13,gtol=1e-7,maxiter=450,maxls=40))
    if not opt.success:raise RuntimeError(str(opt.message))
    return unpack(change(opt.x))

def fit_given(z,mask,k):
    st=starting(z,mask,k)
    out=[]
    t=sufficient(z,mask)
    for j in range(3):
        u=t[k==j]
        opt=minimize(lambda v:np.mean(nll(u,v)),st[j],method='L-BFGS-B',
                  bounds=[(-8.,8.),(.01,4.),(.02,3.5),(.05,.995)],
                  options=dict(ftol=1e-12,maxiter=350))
        assert opt.success or np.linalg.norm(opt.jac)<.005
        out.append(opt.x)
    return np.stack(out)

def main():
    d,f,ft,g,t,y,w,tab,day,post,k=data()
    rows=[];support=[];moment=[];cross=[]
    fit=day<=FIT
    fields=get_fields(w,g)
    components={}
    for key,(values,mask,v) in fields.items():
        params,theta=fit_field(values[fit],mask[fit],v[fit],k[fit],key)
        z,jac,bad=inverse(values,mask,v,params)
        components[key]=z
        for period,subset in [('fit',fit),('later',~fit)]:
            refit=theta if period=='fit' else fit_given(z[subset],mask[subset],k[subset])
            support.append(dict(field=key,period=period,low=params[0],high=params[1],season=params[2],
                  outside=bad[subset].sum(),slots=mask[subset].sum(),n_days=subset.sum()))
            for j in range(3):
                ix=(k==j)&subset
                mu,sd,ar,phi=theta[j]
                m=mask[ix]
                delta=(m[:,1:]&m[:,:-1])
                zv=z[ix]
                dx=np.diff(zv,axis=1)[delta]
                means=weighted_mean(zv,m)
                sample_sd=np.sqrt(weighted_mean(np.diff(zv,axis=1)**2,delta)-weighted_mean(np.diff(zv,axis=1),delta)**2)
                pred=np.sqrt(2*ar**2*(1-phi))
                mr,sr,rr,pr=refit[j]
                rows.append(dict(field=key,period=period,state=j,n=ix.sum(),mu=mr,day_sd=sr,
                    ar_sd=rr,phi=pr,half_life_min=-15*np.log(2)/np.log(pr),
                    measured_delta=dx.std(),fit_delta=pred,day_sample_sd=sample_sd.mean(),
                    spread_sd=sample_sd.std(),iid_approx=sample_sd.mean()/np.sqrt(2*(delta.sum(1).mean()-1)),
                    delta_skew=skew(dx),delta_excess_kurtosis=kurtosis(dx),
                    mean_obs=means.mean(),crossday_sd=means.std(),max_p=pmean(post[ix])))
                for h in (1,2,4,8,12,16,24,32):
                    m2=m[:,h:]&m[:,:-h]
                    emp=np.mean((zv[:,h:]-zv[:,:-h])[m2]**2)/2
                    moment.append(dict(field=key,period=period,state=j,lag=h,
                             fitted=ar**2*(1-phi**h),empirical=emp))
        print(key,params.round(5),theta.round(4),flush=True)
    for period,ix in [('fit',fit),('later',~fit)]:
        for j in range(3):
            sel=ix&(k==j)
            m=fields['actual'][1][sel]
            u=components['actual'][sel];z=components['nwp'][sel]
            um=weighted_mean(u,m); zm=weighted_mean(z,m)
            for h in (1,2,4,8,12,16,24,32):
                fm=m[:,h:]&m[:,:-h]
                du=(u[:,h:]-u[:,:-h])[fm]
                dz=(z[:,h:]-z[:,:-h])[fm]
                cross.append(dict(period=period,state=j,lag=h,corr_delta=corr(du,dz),
                    corr_day=corr(um,z.mean(1)),corr_intraday=corr((u-um[:,None])[m],(z-zm[:,None])[m]),
                    delta_actual_on_nwp=dz@du/(dz@dz),delta_nwp_on_actual=dz@du/(du@du)))
    a=save(rows,'process_parameters')
    save(support,'support');save(moment,'semivariogram');save(cross,'coupling_lags')
    print(a[['field','period','state','n','mu','day_sd','ar_sd','phi','measured_delta','fit_delta']].round(4).to_string(index=False))

def pmean(p):
    return p.max(1).mean()

if __name__=='__main__':main()
