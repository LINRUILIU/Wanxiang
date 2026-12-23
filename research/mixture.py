"""State-conditioned weather correction and physical response. Pure NumPy + pandas."""
import numpy as np
import analog
import sky

def observations(g,t,labels):
    base=analog.obs(g)
    if labels=='measured': return base
    temp=np.log(np.maximum(np.diff(t,2,axis=1).std(1),1e-8))
    if labels=='temperature': return np.column_stack((base[:,0],temp))
    if labels=='both': return np.column_stack((base,temp))
    raise ValueError(labels)

def fit_variant(train,labels='measured',bounds='learn',nstates=3,robust=False):
    d=train.sort_values(['site','time'])
    f,ft,g,t=[d[k].to_numpy(float).reshape(-1,96) for k in ['nwp_ghi','nwp_temp','lmd_ghi','lmd_temp']]
    names=sorted(d.site.unique())
    co={}
    for s,b in d.groupby('site'):
        X=analog.response(b.lmd_ghi.to_numpy(float),b.lmd_temp.to_numpy(float))
        co[s]=np.linalg.lstsq(X,(b.power_mw/b.capacity_mw).values,rcond=None)[0]
    w=sky.recover(f,ft)
    scale=(w['length']/48)**1.2
    state_obs=observations(g,t,labels)
    state=analog.learn_states(state_obs.reshape(len(names),-1,state_obs.shape[-1]),nstates)
    p=state['prob']
    bounds=sky.estimate_bounds(w,p) if bounds=='learn' else (.57,3.57)
    F=sky.weather_features(w,bounds)
    rate=p/np.maximum(1e-9,p.sum(0))
    means=rate.T@F
    center=F[:,None,:]-means
    cov=np.einsum('nk,nki,nkj->kij',rate,center,center)+np.diag([.02,.00045])
    # Three independent weather regressions. For physical stability, factor out
    # the daily solar envelope before fitting, and only use its daylight support.
    cloud=sky.logit(w['proxy'],*bounds)
    env=w['env']
    base=env*scale[:,None]
    valid=env>.09
    Z=F[:,0,None]
    design=np.stack((np.ones_like(f),np.broadcast_to(Z,f.shape),cloud-Z),axis=-1)
    X=design[valid]
    y=g[valid]/1000/base[valid]
    betas=[]
    quantiles=[]
    for k in range(nstates):
        weight=(base*p[:,k,None])[valid]
        beta=np.linalg.solve(X.T@(X*weight[:,None])+np.diag([0.,.15,.6]),X.T@(y*weight))
        if robust:
            # IRLS for smoothed absolute loss on normalized irradiance.
            for _ in range(20):
                wt=weight/np.sqrt((y-X@beta)**2+.004**2)
                new=np.linalg.solve(X.T@(X*wt[:,None])+np.diag([0.,1.,3.]),X.T@(y*wt))
                gap=np.max(abs(new-beta))
                beta=new
                if gap<1.e-6: break
        dif=y-X@beta
        order=np.argsort(dif)
        cdf=np.cumsum(weight[order])
        qs=np.interp((np.arange(151)+.5)/151,cdf/max(cdf[-1],1e-12),dif[order])
        betas.append(beta)
        quantiles.append(qs)
    return dict(sites=names,co=co,state=state,means=means,cov=cov,bounds=bounds,obs=labels,
                betas=np.stack(betas),quantiles=np.stack(quantiles))

def posterior(model,w,hg,ht,s,*,memory='pooled',use_sd=True):
    st=model['state']
    v=observations(hg,ht,model['obs'])
    e=analog.density((v-st['center'])/st['spread'],st['mu'],st['cov'])
    if memory=='one':
        e=e[-1:]
    prior=analog.forward(e[None],st['A'],st['pi'])[0,-1]
    if memory=='site':
        prior=prior@st['local'][model['sites'].index(s)]
    elif memory=='iid':
        prior=st['mass']
    else:
        prior=prior@st['A']
    x=sky.weather_features(w,model['bounds'])[0]
    k=2 if use_sd else 1
    lik=analog.density(x[:k],model['means'][:,:k],model['cov'][:,:k,:k])
    return analog.norm(lik*prior)

def predict_ghi(model,s,hg,ht,f,ft,*,memory='pooled',use_sd=True,point='median',intraday=True,
                daily=True,return_prob=False,w=None):
    if w is None:
        w=sky.recover(f,ft)
    p=posterior(model,w,hg,ht,s,memory=memory,use_sd=use_sd)
    z=sky.logit(w['proxy'][0],*model['bounds'])
    b=model['betas']
    mu=b[:,0]+b[:,1]*(z.mean() if daily else model['means'][:,0])
    values=mu[:,None]+b[:,2,None]*(z-z.mean())*float(intraday)
    if point=='mean':
        ratio=p@values
    elif point=='hard':
        j=p.argmax()
        ratio=values[j]+np.median(model['quantiles'][j])
    elif point=='soft':
        ratio=p@(values+np.median(model['quantiles'],axis=1)[:,None])
    elif point=='median':
        qs=model['quantiles']
        scenarios=(values[:,None,:]+qs[:,:,None]).reshape(-1,len(f))
        ratio=analog.wmedian(scenarios,np.repeat(p,qs.shape[1]))
    else:raise ValueError(point)
    g=np.maximum(0,1000*ratio*w['env'][0]*(w['length'][0]/48)**1.2)
    return (g,p) if return_prob else g

def predict_variant(model,history,forecast,**kwargs):
    s=forecast.site.iloc[0]
    f,ft=[forecast[k].to_numpy(float) for k in ['nwp_ghi','nwp_temp']]
    hg,ht=[history[k].to_numpy(float).reshape(-1,96) for k in ['lmd_ghi','lmd_temp']]
    g=predict_ghi(model,s,hg,ht,f,ft,**kwargs)
    ratio=analog.response(g,ft)@model['co'][s]
    return np.clip(ratio,0,1)*forecast.capacity_mw.to_numpy(float)

def fit(train):
    return fit_variant(train)

def predict(models,history,forecast):
    return predict_variant(models,history,forecast)
