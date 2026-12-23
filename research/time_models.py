"""Classical regression and state-space baselines. No intra-day updating."""
from common import *
from design import solar,variability
from scipy.optimize import minimize, minimize_scalar
from statsmodels.tsa.statespace.sarimax import SARIMAX

def exog(f):
    mu=solar(f)[-1]
    return np.stack([np.ones_like(mu),mu,variability(f)],axis=-1)

def local_level(e,h):
    """Bias random walk + independent measurement noise. Fit Q/R by profile likelihood."""
    def filter_ratio(q,z):
        # Initial variance one measurement variance, level centered on zero.
        a=np.zeros(z.shape[:-1])
        P=1.
        sq=np.zeros_like(a)
        logdet=0.
        for j in range(z.shape[-1]):
            pred=P+q
            K=pred/(1+pred)
            innovation=z[...,j]-a
            sq+=innovation**2/(1+pred)
            logdet+=np.log1p(pred)
            a+=K*innovation
            P=(1-K)*pred
        return a,logdet+z.shape[-1]*np.log(np.maximum(sq/z.shape[-1],1e-14))
    opt=minimize_scalar(lambda a:filter_ratio(np.exp(a),e)[1],bounds=(-15,3),method='bounded')
    return filter_ratio(np.exp(opt.x),h)[0]

def restore(f,z,b):
    scale,env,_,mu=solar(f)
    return np.maximum(0,1000*scale[:,None]*env*(z-b*mu)[:,None]+b*f)

def daily_predict(train,x,kind):
    """Forecast one daily normalized GHI level, then restore the sub-day pattern."""
    pred=np.zeros_like(x.f)
    for site,d in train.groupby('site'):
        f,_,g,_,_=arrays(d)
        s=x.s==site
        X=exog(f)
        y=solar(g)[-1]
        hx=exog(x.hf[s])
        hy=solar(x.hg[s])[-1]
        fx=exog(x.f[s])
        beta=np.linalg.lstsq(X,y,rcond=None)[0]
        daily=fx@beta
        if kind=='kalman':
            daily+=local_level(y-X@beta,hy-hx@beta)
        elif kind=='sarimax':
            # Daily seasonal AR errors. Filter the seven allowed days per sample,
            # always starting with a fresh stationary state.
            res=SARIMAX(y,exog=X,order=(1,0,0),seasonal_order=(1,0,0,7),
                        trend='n',concentrate_scale=True).fit(disp=False,maxiter=180)
            if not res.mle_retvals['converged']:
                res=res.model.fit(method='powell',disp=False,start_params=res.params,maxiter=300)
            daily=np.array([res.apply(h,exog=H,refit=False).forecast(1,exog=u[None,:])[0]
                            for H,h,u in zip(hx,hy,fx)])
        elif kind!='regression':
            raise ValueError(kind)
        # Same curve reconstruction for all three daily methods.
        sf,ef,_,mf=solar(f)
        a=f/1000-sf[:,None]*ef*mf[:,None]
        c=g/1000-sf[:,None]*ef*y[:,None]
        b=np.clip((a*c).sum()/max(1e-9,(a*a).sum()),0,1.4)
        pred[s]=restore(x.f[s],daily,b)
    return convert(physics_fit(train),x.s,pred,x.ft)

def detailed_x(f,t):
    scale,env,_,z=solar(f)
    return np.concatenate([response(f,t),(scale[...,None]*env)[...,None],
                            (scale[...,None]*env*z[...,None])[...,None]],axis=-1)

def lag96(train,x,seasonal=True):
    """SARIMAX(1,0,0)x(1,0,0,96), conditional least squares, no future measurements.
    Error e=(y-Xb) obeys (1-aL)(1-bL^96)e_t=innovation_t.
    """
    out=np.zeros_like(x.f)
    for site,d in train.groupby('site'):
        f,ft,_,_,y=arrays(d)
        X=detailed_x(f,ft).reshape(-1,5)
        y=y.ravel()
        ix=x.s==site
        beta=np.linalg.lstsq(X,y,rcond=None)[0]
        a,b=0.,0.
        if seasonal:
            def diff(v,a,b):
                return v[97:]-a*v[96:-1]-b*v[1:-96]+a*b*v[:-97]
            # Profile beta for fixed AR coefficients via exact small Gram matrices.
            zz=np.column_stack((y,X))
            Z=np.stack([zz[97:],zz[96:-1],zz[1:-96],zz[:-97]],axis=1)
            m=Z.reshape(len(Z),-1)
            gram=(m.T@m).reshape(4,6,4,6)
            def loss(q,p=False):
                u,v=q
                c=np.array([1.,-u,-v,u*v])
                M=np.einsum('i,ijkl,k->jl',c,gram,c)
                w=np.linalg.solve(M[1:,1:],M[1:,0])
                return w if p else M[0,0]-M[0,1:]@w
            opt=minimize(loss,[.75,.10],bounds=[(-.995,.995)]*2,method='L-BFGS-B')
            a,b=opt.x
            beta=loss(opt.x,True)
        residual=x.hy[ix]-detailed_x(x.hf[ix],x.hft[ix])@beta
        yesterday=residual[:,-1]
        init=yesterday[:,-1]-b*residual[:,-2,-1]
        forecast_error=b*yesterday+init[:,None]*(a**np.arange(1,97))
        out[ix]=detailed_x(x.f[ix],x.ft[ix])@beta+forecast_error
    return np.where(x.f>0,np.clip(out,0,1),0.)
