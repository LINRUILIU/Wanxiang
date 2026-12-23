"""Controlled parameter recovery. Simulate AR paths by recursion, refit by likelihood.

The calibration constants are rounded and chosen for a PV-like stress test.
No teacher parameters are assumed known. The true shifts are never passed to fit().
"""
from base import *
import gaussian as gj
import structure as st
from scipy.signal import lfilter
from concurrent.futures import ProcessPoolExecutor

REPS=48
A,F,R=.45,1.35,.60
U,V,W=.56,1.12,.38
PHI,PSI=.825,.945
COLUMNS=['sd_day_actual','sd_day_nwp','day_corr','fast_sd','slow_sd','other_sd','phi','psi',
         'day_share','fast_share','slow_share','level_explained','day_explained']


def design(h):
    # Independent check of the three contributions for a finite daylight window.
    g=h/h.sum(1,keepdims=True)
    one=np.ones(N)
    fast=V**2*PHI**LAG
    slow=U**2*PSI**LAG
    zz=F**2+(U**2+W**2)*PSI**LAG
    yz=A*F*R+slow
    quad=lambda K:np.einsum('ij,ij->i',g@K,g).mean()
    vf,vs=quad(fast),quad(slow)
    total=A*A+vf+vs
    return dict(sd_day_actual=A,sd_day_nwp=F,day_corr=R,fast_sd=V,slow_sd=U,other_sd=W,
             phi=PHI,psi=PSI,day_share=A*A/total,fast_share=vf/total,slow_share=vs/total,
             level_explained=quad(yz@np.linalg.solve(zz,yz.T))/total,
             day_explained=(F*R)**2*(one@np.linalg.solve(zz,one)))


def simulate(seed,h):
    rng=np.random.default_rng(seed)
    n=len(h)
    def path(sd,rho):
        eps=sd*rng.standard_normal((n,N))
        eps[:,1:]*=np.sqrt(1-rho**2)
        return lfilter([1.],[1.,-rho],eps,axis=1)
    u,v=rng.standard_normal((2,n,1))
    d=A*u
    f=F*(R*u+np.sqrt(1-R**2)*v)
    shared=path(U,PSI)
    y=.35+d+shared+path(V,PHI)
    z=.30+f+shared+path(W,PSI)
    return np.where(h,y,0.),z,d[:,0]


def fit_trial(args):
    seed,h=args
    y,z,d=simulate(seed,h)
    t,nll,free,steps=gj.fit(y,z,h,[0.,.6,1.3,.85],[0.,1.,.7,.93],'shared','general')
    records={**st.fields(t,'shared','general'),**st.quantities(t,'shared','general',h)}
    p=gj.decode(t,'shared','general')
    mu,K=gj.kernel(t,'shared','general')
    # Additional comparison to hidden truth, not a prediction performance estimate.
    dhat=p['cd']*((z-mu[N:])@np.linalg.solve(K[N:,N:],np.ones(N)))
    return dict(seed=seed,n=len(h),evals=steps,hidden_corr=corr(d,dhat),
                **{key:records[key] for key in COLUMNS})


def main(jobs):
    d=descriptive()
    h=d.mask[d.k==1]
    true=design(h)
    with ProcessPoolExecutor(max_workers=jobs) as workers:
        rows=list(workers.map(fit_trial,[(RNG_SEED+2000+j,h) for j in range(REPS)]))
    r=save(rows,'recovery_trials')
    result=[]
    for key in COLUMNS:
        x=r[key].values
        lo,hi=interval(x)
        result.append(dict(quantity=key,n=len(x),truth=true[key],average=x.mean(),bias=x.mean()-true[key],
                  rmse=np.sqrt(np.mean((x-true[key])**2)),sd=x.std(ddof=1),lo=lo,hi=hi))
    print(save(result,'recovery').round(5).to_string(index=False))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=4)
    main(parser.parse_args().jobs)
