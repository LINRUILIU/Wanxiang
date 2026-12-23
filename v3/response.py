"""Weather-conditioned irradiance and temperature estimates. NumPy only.

All coefficients and supports are fit on the supplied training prefix.
No date-indexed rules or saved observations enter day-ahead predictions.
"""
import numpy as np

def sun_scale(length):
    # First-order expansion of v2's day-length law near 12 hours.
    return 1.0 + 1.2 * (length / 48.0 - 1.0)

def average(values,weights):
    return (values * weights).sum(-1)/np.maximum(weights.sum(-1),1e-12)

def log_odds(values,edges):
    lo,hi=edges
    p=np.clip((values-lo)/(hi-lo),1e-6,1-1e-6)
    return np.log(p)-np.log1p(-p)

def support(clear,valid,prob):
    """Fit the two asymptotes by a profiled one-step Gaussian pseudo-likelihood.

    Class-specific variance of transformed increments is estimated analytically.
    The change-of-variable term discourages a change of scale for its own sake.
    """
    i,t=np.nonzero(valid[:,1:]&valid[:,:-1])
    a,b=clear[i,t],clear[i,t+1]
    low,high=clear[valid].min(),clear[valid].max()
    width=high-low
    mass=prob[i]
    count=mass.sum(0)
    def cost(l,h):
        delta=np.log((b-l)*(h-a)/((a-l)*(h-b)))
        variance=(delta**2@mass)/np.maximum(count,1)
        jacobian=np.log((b-l)*(h-b)/(h-l)).sum()
        return .5*np.log(np.maximum(variance,1e-15))@count+jacobian
    grid=width*np.geomspace(.0002,.15,27)
    l,h=low-.01*width,high+.01*width
    for _ in range(2):
        l=min(low-grid,key=lambda x:cost(x,h))
        h=min(high+grid,key=lambda x:cost(l,x))
    return float(l),float(h)

def ar_persistence(values,valid,prob):
    """Moment estimate. The daily random intercept cancels at either lag."""
    def moment(lag):
        mask=valid[:,lag:]&valid[:,:-lag]
        diff=values[:,lag:]-values[:,:-lag]
        return ((diff*diff*mask).sum(1)@prob)/(mask.sum(1)@prob)
    ratio=(moment(8)/moment(1)).mean()
    lo,hi=0.,.995
    for _ in range(25):
        rho=(lo+hi)*.5
        if (1-rho**8)/(1-rho)<ratio:lo=rho
        else:hi=rho
    return (lo+hi)*.5

def mean_ar(x,mask,rho):
    # BLUE for the level of a contiguous AR(1) sequence.
    n=np.arange(len(x))
    left=x[n,mask.argmax(1)]
    right=x[n,x.shape[1]-1-mask[:,::-1].argmax(1)]
    den=(1-rho)*mask.sum(1)+2*rho
    return ((1-rho)*(mask*x).sum(1)+rho*(left+right))/den

def forecast_level(z,rho):
    return ((1-rho)*z.sum(-1)+rho*(z[...,0]+z[...,-1]))/((1-rho)*z.shape[-1]+2*rho)

def fit_response(g,env,length,z,prob):
    valid=env>.04
    clear=g/np.maximum(1e-7,1000*env*sun_scale(length)[:,None])
    edges=support(clear,valid,prob)
    y=np.where(valid,log_odds(clear,edges),0.)
    rho_y=ar_persistence(y,valid,prob)
    rho_z=ar_persistence(z,np.ones_like(valid),prob)
    x=z-average(z,valid)[:,None]
    u=y-average(y,valid)[:,None]
    shape=((x*u*valid).sum(1)@prob)/((x*x*valid).sum(1)@prob)
    return edges,y,valid,rho_y,rho_z,shape

def estimate(z,prob,fit,ar=True,pooled=True):
    """Fit offsets and a daily slope separately from within-day alignment."""
    edges,y,valid,ry,rz,shape=fit
    if not ar:ry=rz=0.
    anchor=forecast_level(z,rz)
    target=mean_ar(y,valid,ry)
    offset=mean_ar(z,valid,ry)-anchor
    adjusted=target[:,None]-offset[:,None]*shape
    center_x=anchor@prob/prob.sum(0)
    center_y=(adjusted*prob).sum(0)/prob.sum(0)
    dx=anchor[:,None]-center_x
    dy=adjusted-center_y
    cov=(dx*dy*prob).sum(0)
    var=(dx*dx*prob).sum(0)
    slope=cov.sum()/var.sum() if pooled else cov/var
    co=np.stack((center_y-slope*center_x,np.broadcast_to(slope,shape.shape),shape),axis=1)
    return (edges,rz,co)

def curve(params,z,env,length,state):
    low_high,rho,co=params
    low,high=low_high
    anchor=forecast_level(z,rho)
    b=co[state]
    base=b[...,0]+b[...,1]*anchor
    cloud=base[...,None]+b[...,2,None]*(z-anchor[...,None])
    clear=low+(high-low)/(1+np.exp(-np.clip(cloud,-30,30)))
    return 1000*env*np.asarray(sun_scale(length))[...,None]*clear


def fit_temperature(g,t,ft,signal,env,length,prob,cycle):
    """Separate forecast thermal background from the common daylight signal."""
    valid=env>.04
    clear=g/np.maximum(1e-7,1000*env*sun_scale(length)[:,None])
    cel=t-cycle
    x=clear-average(clear,valid)[:,None]
    y=cel-average(cel,valid)[:,None]
    beta=(x*y*valid).sum()/(x*x*valid).sum()
    target=average(cel-beta*clear,valid)
    bg=(ft-signal).mean(1)
    X=np.column_stack((prob,length-48,bg))
    theta=np.linalg.lstsq(X,target,rcond=None)[0]
    return beta,theta

def temperature(model,g,env,length,ft,signal,cycle,state):
    beta,theta=model
    clear=g/np.maximum(1e-7,1000*env*np.asarray(sun_scale(length))[...,None])
    bg=(ft-signal).mean(-1)
    estimate=theta[state]+theta[-2]*(length-48)+theta[-1]*bg
    return estimate[...,None]+cycle+beta*clear


def share_increment(z,prob,fit):
    """Estimate a common reverse regression coefficient from daylight pairs."""
    edges,y,valid,ry,rz,old=fit
    mask=valid[:,1:]&valid[:,:-1]
    actual=np.diff(y,axis=1)
    pred=np.diff(z,axis=1)
    var_y=((actual*actual*mask).sum(1)@prob)
    var_z=((pred*pred*mask).sum(1)@prob)
    reverse=(actual*pred*mask).sum()/var_y.sum()
    slope=reverse*var_y/np.maximum(var_z,1e-12)
    return (edges,y,valid,ry,rz,slope),reverse

def centers(params,z):
    edges,rho,co=params
    level=forecast_level(z,rho)
    return (co[:,0,None]+co[:,1,None]*level[...,None,None]+
            co[:,2,None]*(z-level[...,None])[...,None,:])

def spread(params,z,fit,prob):
    """Classwise dispersion of a held day given its forecast, on the log-odds scale."""
    _,y,valid,_,_,_=fit
    residual=y[:,None,:]-centers(params,z)
    weight=valid[:,None,:]*prob[:,:,None]
    return np.sqrt((residual**2*weight).sum((0,2))/weight.sum((0,2)))

def latent_to_ghi(params,location,env,length):
    l,h=params[0]
    p=1/(1+np.exp(-np.clip(location,-30,30)))
    return 1000*env*np.asarray(sun_scale(length))[...,None]*(l+(h-l)*p)

def approx_cdf(x):
    """Smooth normal-CDF approximation, no SciPy dependency."""
    return .5+.5*np.tanh(np.sqrt(2/np.pi)*(x+.044715*x*x*x))

def displacement(params,sigma,z,env,length,posterior,kind='linear'):
    """Influence of minority states on the conditional median in latent space."""
    mu=centers(params,z)
    winner=posterior.argmax(-1)
    primary=np.take_along_axis(mu,winner[...,None,None],axis=-2)[...,0,:]
    def cdf(y):
        return (posterior[...,None]*approx_cdf((y[...,None,:]-mu)/sigma[:,None])).sum(-2)
    if kind=='linear':
        change=np.sqrt(2*np.pi)*sigma[winner][...,None]*(.5-cdf(primary))
        target=primary+change
    elif kind=='median':
        lower,upper=mu.min(-2),mu.max(-2)
        for _ in range(23):
            mid=.5*(lower+upper)
            to_right=cdf(mid)<.5
            lower=np.where(to_right,mid,lower)
            upper=np.where(to_right,upper,mid)
        target=.5*(lower+upper)
    else:
        raise ValueError(kind)
    return (latent_to_ghi(params,target,env,length)-
            latent_to_ghi(params,primary,env,length))


def fit_power(g,t,ratio,site):
    """Use the within-day signal to estimate common temperature and GHI slopes.

    Each day's multiplicative gain is a nuisance parameter at training only.
    A future day uses the station's mean gain, never target-day observations.
    """
    x=g/1000.0
    good=x>.01
    if good.sum(1).min()<3:raise ValueError('incomplete training days')
    X=np.stack((t-25,x),axis=-1)
    mean_x=(X*good[...,None]).sum(1)/good.sum(1)[:,None]
    design=(X-mean_x[:,None,:])[good]
    y=ratio/np.maximum(.01,x)
    mu=average(y,good)
    b=np.zeros(2)
    for _ in range(4):
        level=mu/(1+mean_x@b)
        residual=(y-mu[:,None])/np.maximum(1e-8,level[:,None])
        b=np.linalg.lstsq(design,residual[good],rcond=None)[0]
    gain=mu/(1+mean_x@b)
    return {s:np.mean(gain[site==s])*np.array([1-25*b[0],b[0],b[1]]) for s in np.unique(site)}
