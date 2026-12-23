"""Mechanism stress test with new latent paths. No v2 files or target dates are scored.

All model parameters come from the first 205 days. To isolate weather decisions,
both synthetic truth and candidates use the same temperature and power map.
The previous state is known in the simulation. A trial is 12 independent state
pairs per site. This is not an estimate of achieved blind-test performance.
"""
from panel import *
from observed import parameters,transformed
from process import FIT,fit_given,nll,sufficient
from joint import fit_kernel,simulate
from scipy.special import expit

REPS=3000
CHUNK=100
SCENARIOS=[('pooled',False,1.),('site',True,1.),('no_thermal_info',False,0.)]

def stationary(A):
    pi=np.full(3,1/3)
    for _ in range(150):pi=pi@A
    np.testing.assert_allclose(pi@A,pi,atol=1e-8)
    return pi

def prepare():
    d=load_data(FIT)
    model=v2.fit(d)
    co,((_,_,_,_,A,_),bounds,means,cov,betas)=model
    f,t,g,_,_=arrays(d)
    probs=state_train(model,d)
    p=probs.reshape(3,-1,3)
    counts=np.einsum('sni,snj->sij',p[:,:-1],p[:,1:])
    station=norm(counts+12*A)
    w=sky.recover(f,t)
    tf=v2._logit(w['proxy'],*bounds)
    density=fit_given(tf,np.ones_like(f,bool),probs.argmax(1))
    thermal=read('gate_thermal').set_index('cut').loc[FIT]
    fields=transformed(w,g)
    a,h,ty=fields['actual']
    z,_,tz=fields['nwp']
    ref=read('observed_states')
    ref=ref.loc[ref.period=='fit'].reset_index(drop=True)
    np.testing.assert_array_equal(ref.site,sites(d))
    np.testing.assert_array_equal(ref.date,d.time.dt.strftime('%Y-%m-%d').to_numpy()[::96])
    k=ref.process_ref.values
    kernel=[fit_kernel(a[k==j],z[k==j],h[k==j],ty[j],tz[j]) for j in range(3)]
    return dict(co=np.stack([co[s] for s in 'ABC']),A=A,station=station,mass=probs.mean(0),
       pi=np.stack([stationary(m) for m in station]),global_pi=stationary(A),bounds=bounds,
       means=means,cov=cov,betas=betas,env=w['env'],length=w['length'],thermal=thermal,
       actual=parameters('actual')[0],nwp=parameters('nwp')[0],ty=ty,tz=tz,density=density,kernel=kernel)

def categorical(prob,uniform):
    return (uniform[:,None]>prob.cumsum(-1)[:,:-1]).sum(1)

def generate(info,rng,local,thermal_signal):
    site=np.tile(np.repeat(np.arange(3),12),CHUNK)
    n=len(site)
    date=FIT*site+rng.integers(FIT,size=n)
    length=info['length'][date]
    env=info['env'][date]
    season=(length-48)/8.4
    A=info['A']
    pi=info['pi'][site] if local else np.broadcast_to(info['global_pi'],(n,3))
    prev=categorical(pi,rng.random(n))
    local_A=info['station'][site,prev]
    state=categorical(local_A if local else A[prev],rng.random(n))
    u=np.empty_like(env)
    f=np.empty_like(env)
    cond=np.empty_like(env)
    for j in range(3):
        ix=state==j
        fit=info['kernel'][j]
        ty=info['ty'][j];tf=info['tz'][j]
        u[ix],f[ix]=simulate(ty,tf,fit,rng,int(ix.sum()))
        # Conditional Gaussian location in the synthetic world only.
        rf=tf[3];sf=tf[1];af=tf[2]
        den=2+(N-2)*(1-rf)
        shrink=(den*sf**2)/(den*sf**2+(1+rf)*af**2)
        x=f[ix]-tf[0]
        common=shrink*((1-rf)*x.sum(1)+rf*(x[:,0]+x[:,-1]))/den
        b=fit['beta']
        cond[ix]=ty[0]+b*x+(fit['c']/sf**2-b)*common[:,None]
    lo,hi,_=info['nwp']
    signal=lo+(hi-lo)*expit(f)
    z=v2._logit(signal,*info['bounds'])
    F=v2._describe(z)
    temp=info['thermal']
    offsets=temp[['bg_low','bg_mixed','bg_high']].values
    bg=offsets.mean()+thermal_signal*(offsets[state]-offsets.mean())+temp.temp_sd*rng.normal(size=n)
    ft=(bg+temp.season*season+np.array([0,temp.site_B,temp.site_C])[site])[:,None]+v2.TEMP_CYCLE+signal
    typ=-.5*((bg[:,None]-offsets)/temp.temp_sd)**2
    ll=loggauss(F,info['means'],info['cov'])
    t=sufficient(z,np.ones(z.shape,bool))
    full=np.stack([-nll(t,th) for th in info['density']],axis=1)
    q=dict(frozen=posterior(ll,A[prev]),no_history=posterior(ll,info['mass']),
           site_prior=posterior(ll,local_A),add_temp=posterior(ll+typ,A[prev]),
           full_density=posterior(full,A[prev]))
    low,high,amp=info['actual']
    def truth_ghi(path):
        return env*(1+amp*season[:,None])*(low+(high-low)*expit(path))
    co=info['co'][site]
    ground=pow_ratio(co,truth_ghi(u),ft)
    conditional=pow_ratio(co,truth_ghi(cond),ft)
    # Use only monotone portions of the power map for a conditional median claim.
    assert (co[:,0,None]+co[:,1,None]*ft+2*co[:,2,None]*env*(1+amp*season[:,None])*high/1000).min()>0
    B=1000*env*(length[:,None]/48)**1.2
    paths=[]
    for beta in info['betas']:
        curve=B*np.maximum(0,beta[0]+beta[1]*F[:,:1]+beta[2]*(z-F[:,:1]))
        paths.append(pow_ratio(co,curve,ft))
    paths=np.stack(paths,axis=1)
    score=loss(paths,ground[:,None,:])
    baseline=rows(score,q['frozen'].argmax(1))
    result={}
    for key,r in q.items():
        c=r.argmax(1)
        result[key]=np.stack([(c!=state).astype(float),c!=q['frozen'].argmax(1),
              baseline-rows(score,c),((r-np.eye(3)[state])**2).sum(1)],axis=-1)
    result['state_given']=np.stack([np.zeros(n),state!=q['frozen'].argmax(1),
              baseline-rows(score,state),np.zeros(n)],axis=-1)
    result['state_and_law_given']=np.stack([np.zeros(n),state!=q['frozen'].argmax(1),
              baseline-loss(conditional,ground),np.zeros(n)],axis=-1)
    detail=np.stack((state,rows(score,state)-loss(conditional,ground),
           loss(rows(paths,state),conditional),baseline-rows(score,state)),axis=1)
    return result,detail

def main():
    assert REPS%CHUNK==0
    info=prepare()
    rows=[];groups=[]
    for scenario,local,thermal in SCENARIOS:
        rng=np.random.default_rng(SEED+34)
        data={};shapes=[]
        for _ in range(REPS//CHUNK):
            res,shape=generate(info,rng,local,thermal)
            for key,arr in res.items():
                data.setdefault(key,[]).append(arr.reshape(CHUNK,36,4))
            shapes.append(shape)
        for name,buf in data.items():
            a=np.concatenate(buf,axis=0)
            mean=a.mean(1)
            risk=a[:,:,0].sum(1)
            change=a[:,:,1].sum(1)
            d=mean[:,2]
            rows.append(dict(scenario=scenario,arm=name,reps=REPS,n=REPS*36,
                   state_error=mean[:,0].mean(),no_flip=np.mean(change==0),
                   no_error=np.mean(risk==0),several_errors=np.mean(risk>=2),
                   brier=mean[:,3].mean(),gain=d.mean(),mcse=d.std(ddof=1)/np.sqrt(REPS),
                   frac_gained=np.mean(d>1e-8),frac_lost=np.mean(d< -1e-8),
                   p05=np.quantile(d,.05),p95=np.quantile(d,.95)))
        values=np.concatenate(shapes,axis=0)
        for j in range(3):
            v=values[values[:,0]==j]
            groups.append(dict(scenario=scenario,state=j,n=len(v),within_gain=v[:,1].mean(),
                     avg_path_distance=v[:,2].mean(),gate_gain=v[:,3].mean()))
    t=save(rows,'stress')
    print(t[['scenario','arm','state_error','no_flip','no_error','several_errors','gain','mcse','frac_gained','frac_lost']].round(5).to_string(index=False))
    print(save(groups,'stress_by_state').round(5).to_string(index=False))

if __name__=='__main__':main()
