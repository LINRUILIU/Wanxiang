"""Fit competing joint processes. All 'later' predictions use the first 205 days."""
from base import *
import gaussian as gj
from scipy.optimize import minimize
from concurrent.futures import ProcessPoolExecutor

GENERAL='shared_general'
PANEL=[('shared','general'),('shared','additive'),('smooth','general')]
CLOUD=[('shared','independent'),('shared','no_actual'),('shared','no_days'),
       ('free','general'),('fast','general'),('innovations','general'),
       ('no_path','general'),('smooth','additive')]
THETA=['b'+str(i) for i in range(11)]


def fields(t,c,o):
    p=gj.decode(t,c,o)
    a,b,g=p['dy'],p['dz'],p['cd']
    sy=p['vy']+(p['q'] if c=='shared' else 0)
    return dict(**p,sd_day_actual=np.sqrt(a),sd_day_nwp=np.sqrt(b),
          day_corr=g/np.sqrt(a*b) if a*b>0. else np.nan,
          day_slope=g/a if a else np.nan,
          day_error_sd=np.sqrt(b+a-2*g),
          day_innovation_sd=np.sqrt(b-g*g/a) if a else np.sqrt(b),
          fast_sd=np.sqrt(p['vy']),total_sd=np.sqrt(sy),
          slow_sd=np.sqrt(p['q']) if c=='shared' else np.nan,
          ratio=np.sqrt(p['vy']/p['q']) if c=='shared' else np.nan,
          other_sd=np.sqrt(p['vz']-p['q']) if c=='shared' else np.nan,
          cross_phi=(p['omega'] if c=='free' else p['phi'] if c=='fast' else
                     np.nan if c in ('innovations','no_path') else p['psi']),
          fast_half=-15*np.log(2)/np.log(p['phi']),slow_half=-15*np.log(2)/np.log(p['psi']))


def quantities(t,c,o,h):
    """Model-implied fractions. Finite daylight, not an infinite-time limit."""
    p=gj.decode(t,c,o)
    a,b,g=p['dy'],p['dz'],p['cd']
    mu,K=gj.kernel(t,c,o)
    A,C,B=K[:N,:N],K[:N,N:],K[N:,N:]
    W=np.linalg.solve(B,C.T).T
    iu=np.linalg.solve(B,np.ones(N))
    w=h/h.sum(1)[:,None]
    def quadratic(Q):return ((w@Q)*w).sum(1).mean()
    # Averages over actual 15-minute masks. Means have been subtracted by state.
    yvar=quadratic(A)
    resid=quadratic(A-W@C.T)
    mismatch=quadratic(A+B-C-C.T)
    given_day=g**2*iu.sum()
    day_ratio=given_day/a if a else np.nan
    zero=mu[0]
    result=dict(var_level=yvar,var_day=a,var_path=yvar-a,day_share=a/yvar,path_share=1-a/yvar,
        level_explained=1-resid/yvar,level_remaining=resid/yvar,
        var_innovation=resid,day_explained=day_ratio,day_remaining=1-day_ratio,
        sd_day_given=np.sqrt(max(0.,a-given_day)),sd_level_given=np.sqrt(resid),
        raw_difference_variance=mismatch,raw_difference_explained=1-resid/mismatch,
        offset_difference_explained=((g-b)**2*iu.sum()/(a+b-2*g) if a+b-2*g>0 else np.nan),
        direct_slope=g*iu.sum(),day_slope_bar=(w@W).sum(1).mean(),
        fixed_point_r2=1-(A-W@C.T).diagonal().mean()/np.mean(A.diagonal()))
    if c=='shared':
        q=p['q']
        fast=p['vy']*p['phi']**LAG
        slow=q*p['psi']**LAG
        vf=quadratic(fast)
        vs=quadratic(slow)
        # Forecast contains none of the fast process under this hypothesis.
        vd=a-given_day
        vslow=quadratic(slow-slow@np.linalg.solve(B,slow.T))
        cov=-g*(w@slow@iu).mean()
        assert abs(vf+vs+a-yvar)<1.e-8 and abs(vf+vslow+vd+2*cov-resid)<1.e-8
        result.update(fast_var=vf,slow_var=vs,fast_share=vf/yvar,slow_share=vs/yvar,
                      fast_residual_share=vf/resid,day_cond_var=vd,slow_cond_var=vslow,day_slow_cond_cov=cov)
    return result


def fit_one(task):
    j,phase,c,o=task
    d=descriptive()
    subset=(d.k==j)&dict(group_masks(d.day))[phase]
    a,z,m=d.a[subset],d.z[subset],d.mask[subset]
    t,val,free,steps=gj.fit(a,z,m,d.ta[j],d.tz[j],c,o)
    return task,t,val,len(free)


def pooled(pars,additive):
    """Map common scales to each state's native coordinates, with separate NWP day variance."""
    # tau, log(variance of forecast-specific AR), log rates, then by state:
    # [state center, log(shared variance), log(forecast daily variance), (daily corr)]
    u,noise,ry,rz=pars[:4]
    mat=pars[4:].reshape(3,-1)
    def make(row):
        center,shared,dz=row[:3]
        vz=np.exp(noise)+np.exp(shared)
        return [center,center,u,dz,0. if additive else row[-1],np.log(4.)+shared,
                np.log(vz),ry,rz,np.exp(shared)/vz,rz]
    return np.array([make(r) for r in mat])


def fit_pooled(fit,phase,additive,d=None):
    if d is None:d=descriptive()
    groups=[]
    start=[]
    for j in range(3):
        ix=(d.k==j)&dict(group_masks(d.day))[phase]
        groups.append(gj.blocks(d.a[ix],d.z[ix],d.mask[ix]))
        par=fit[j,phase,'shared','general'][0]
        start.append(gj.decode(par,'shared'))
    n=sum(len(b.ix) for group in groups for b in group)
    avg=lambda key: np.mean([p[key] for p in start])
    x0=[np.log(avg('dy')),np.log(avg('vz')-avg('q')),np.log(-np.log(avg('phi'))),np.log(-np.log(avg('psi')))]
    bounds=[(-5.,1.),(-6.,1.),(-4.,0.),(-5.,-.05)]
    for p in start:
        x0.extend([p['mu_y'],np.log(p['q']),np.log(p['dz']-p['dy']*additive)])
        bounds.extend([(-6.,6.),(-6.,1.),(-4.,3.)])
        if not additive:
            x0.append(p['cd']/np.sqrt(p['dy']*p['dz']))
            bounds.append((-.995,.995))
    o='additive' if additive else 'general'
    def objective(x):
        t=pooled(x,additive)
        vals,grads=zip(*(gj.likelihood(t[j],groups[j],'shared',o) for j in range(3)))
        J=np.stack([pooled(x+1j*1.e-20*unit,additive).imag/1.e-20 for unit in np.eye(len(x))])
        return sum(vals)/n,np.einsum('ijk,jk->i',J,np.stack(grads))/n
    res=minimize(objective,np.array(x0),method='L-BFGS-B',jac=True,bounds=bounds,
                 options=dict(maxiter=180,ftol=2e-13,gtol=1.e-7,maxcor=20))
    assert np.max(abs(res.jac))<.0005,res
    t=pooled(res.x,additive)
    return [(t[j],gj.likelihood(t[j],groups[j],'shared',o)[0],len(x0)) for j in range(3)]


def pool_task(args):
    fit,phase,additive=args
    return phase,additive,fit_pooled(fit,phase,additive)



def runoff(fits,out_name=''):
    d=descriptive()
    rows0,levels,predict=[],[],[]
    for key,values in fits.items():
        j,phase,c,o=key
        curve='shared' if c=='pooled' else c
        model=c+'_'+o
        t,val,free=values
        sel=(d.k==j)&dict(group_masks(d.day))[phase]
        h=d.mask[sel]
        st=dict(state=j,weather=NAMES[j],period=phase,model=model,curve=curve,offset=o,
                n=sel.sum(),nll=val,parameters=free)
        rows0.append(dict(**st,**fields(t,curve,o),**dict(zip(THETA,t))))
        levels.append(dict(**st,**quantities(t,curve,o,h)))
        if phase!='fit':continue
        other=(d.k==j)&(d.day>START)
        x,z,h=d.a[other],d.z[other],d.mask[other]
        full,cond,hat=gj.evaluate(t,gj.blocks(x,z,h),curve,o)
        u=d.meta.loc[other,['site','date']].copy()
        u['day']=d.day[other]
        u['model']=model;u['weather']=NAMES[j]
        u['observed']=mean(x,h);u['predicted']=mean(hat,h)
        u['raw']=mean(z,h);u['baseline']=t[0]
        u['raw_offset']=t[0]-t[1]
        u['nll_joint']=full;u['nll_cond']=cond
        u['mse']=(u.observed-u.predicted)**2
        u['base_mse']=(u.observed-u.baseline)**2
        u['raw_mse']=(u.observed-u.raw-u.raw_offset)**2
        predict.append(u)
    rows0=save(rows0,out_name+'model_parameters')
    levels=save(levels,out_name+'allocation')
    preds=save(pd.concat(predict,ignore_index=True),out_name+'later_predictions')
    results=[]
    n=365-START
    w=circular_weights(n,7,10000,np.random.default_rng(RNG_SEED))
    for weather,a in preds.groupby('weather'):
        ref=a[a.model==GENERAL].set_index(['site','date']).sort_index()
        for tag,b in a.groupby('model'):
            y=b.set_index(['site','date']).sort_index()
            assert y.index.equals(ref.index)
            m=y.mse.sum()
            delta=y.nll_cond-ref.nll_cond
            gain=y.base_mse-y.mse
            ag=np.zeros((n,7))
            np.add.at(ag,y.day.to_numpy()-(START+1),np.stack([np.ones(len(y)),delta,gain,y.base_mse,
                 y.raw_mse,y.mse,ref.mse-y.mse],axis=1))
            r=w@ag
            low,high=interval(r[:,1]/r[:,0])
            e0,e1=interval(r[:,2]/r[:,3])
            results.append(dict(weather=weather,model=tag,n=len(y),joint_nll=y.nll_joint.sum(),
                nll=y.nll_cond.sum(),extra_nll=delta.sum(),extra_nll_avg=delta.mean(),
                nll_lo=low,nll_hi=high,mean_err=(y.observed-y.predicted).mean(),
                rmse=np.sqrt(m/len(y)),mae=abs(y.observed-y.predicted).mean(),
                r2=1-m/y.base_mse.sum(),lower=e0,upper=e1,
                raw_r2=1-m/y.raw_mse.sum(),without_best_r2=(gain.sum()-gain.max())/
                        (y.base_mse.sum()-y.base_mse.iloc[gain.argmax()])))
    return save(results,out_name+'later_scores')


def main(jobs):
    tasks=[(j,phase,c,o) for j in range(3) for phase in ('fit','later','all') for c,o in PANEL]
    tasks += [(1,phase,c,o) for phase in ('fit','all') for c,o in CLOUD]
    fits={}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for k,theta,nll,npar in pool.map(fit_one,tasks):
            fits[k]=(theta,nll,npar)
            if len(fits)%10==0:print(len(fits),'unconstrained and restricted fits',flush=True)
        simple=[(fits,phase,add) for phase in ('fit','all') for add in (True,False)]
        for phase,additive,pars in pool.map(pool_task,simple):
            for j in range(3):
                fits[j,phase,'pooled','additive' if additive else 'general']=pars[j]
    result=runoff(fits)
    print(result[result.weather==NAMES[1]][['model','extra_nll','nll_lo','nll_hi','r2','raw_r2']].round(5).to_string(index=False))


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=4)
    main(p.parse_args().jobs)
