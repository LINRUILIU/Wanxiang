"""Reconstruct frozen v2 components. Input construction, prediction and truth are separate."""
from pathlib import Path
from dataclasses import dataclass
import sys,os
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
STUDY=ROOT/'research'
OUT=HERE/'results'
OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(STUDY))
from common import DEV,CHECK,N,load_data,prefix,arrays,sites,convert,np,pd
from experiment import inputs_for
from design import train_pairs
from candidate_v2 import solution as v2
import sky

PHASES=('dev','extra','default','reserve')
NAMES=('low','mixed','high')
KEYS=['cut','site','date']
SEED=2453712

def save(df,name):
    df=pd.DataFrame(df)
    df.to_csv(OUT/(name+'.csv'),encoding='utf-8-sig',index=False,float_format='%.11g')
    return df

def read(name):
    return pd.read_csv(OUT/(name+'.csv'))

def norm(a):
    return a/np.maximum(a.sum(-1,keepdims=True),1e-300)

def posterior(log_em,prior):
    logits=log_em+np.log(np.maximum(prior,1e-280))
    return norm(np.exp(logits-logits.max(-1,keepdims=True)))

def loggauss(x,centers,cov):
    d=x[...,None,:]-centers
    return -.5*(np.einsum('...ij,ijk,...ik->...i',d,np.linalg.inv(cov),d)+np.log(np.linalg.det(cov)))

def loss(pred,truth):
    return abs(pred-truth).mean(axis=-1)*100

def rows(a,choice):
    return a[np.arange(len(choice)),choice]

def corr(a,b):
    a,b=np.ravel(a),np.ravel(b)
    ok=np.isfinite(a)&np.isfinite(b)
    if ok.sum()<3:return np.nan
    a,b=a[ok],b[ok]
    return np.corrcoef(a,b)[0,1] if min(a.std(),b.std())>1e-12 else np.nan

def weighted_mean(a,w):
    return (a*w).sum(-1)/np.maximum(w.sum(-1),1e-12)

def save_summary(t,columns,name):
    res=[]
    for group in ([],['phase'],['ref'],['phase','ref'],['site'],['cut','phase']):
        for keys,s in t.groupby(group) if group else [((),t)]:
            if not isinstance(keys,tuple):keys=(keys,)
            row=dict(phase='all',ref=-1,site='all',cut=0,n=len(s))
            row.update(dict(zip(group,keys)))
            row.update(s[columns].mean().to_dict())
            res.append(row)
    return save(res,name)

def state_emission(model,g,t):
    (center,spread,mu,V,A,pi),bounds,means,cov,betas=model[1]
    z=v2._weather(g.reshape(-1,N),t.reshape(-1,N))
    return v2._likelihood((z-center)/spread,mu,V).reshape(*g.shape[:-1],3)

def state_train(model,d):
    _,_,g,t,_=arrays(d)
    sitesN=d.site.nunique()
    A,pi=model[1][0][-2:]
    e=state_emission(model,g,t).reshape(sitesN,-1,3)
    return v2._filter(e,A,pi).reshape(-1,3)

def pow_ratio(coeff,g,t):
    return np.clip(np.einsum('n...k,nk->n...',v2._power(g,t),coeff),0,1)

@dataclass
class Path:
    x:object
    model:tuple
    coeff:np.ndarray
    proxy:np.ndarray
    z:np.ndarray
    env:np.ndarray
    length:np.ndarray
    B:np.ndarray
    p_last:np.ndarray
    prior:np.ndarray
    one:np.ndarray
    mass:np.ndarray
    ll:np.ndarray
    ll_level:np.ndarray
    ll_vol:np.ndarray
    q:np.ndarray
    levels:np.ndarray
    slopes:np.ndarray
    paths:np.ndarray
    powers:np.ndarray

    @property
    def pick(self):return self.q.argmax(1)
    @property
    def pred(self):return rows(self.powers,self.pick)
    @property
    def ghat(self):return rows(self.paths,self.pick)
    @property
    def n(self):return len(self.x.s)

def forecast(model,x,mass):
    co,parameters=model
    state,bounds,means,cov,betas=parameters
    center,spread,mu,V,A,pi=state
    temp=x.ft
    signal,E,L,rmse=v2._cloud(x.f,temp)
    assert np.max(rmse)<.05
    z=v2._logit(signal,*bounds)
    F=v2._describe(z)
    ll=loggauss(F,means,cov)
    level=loggauss(F[:,:1],means[:,:1],cov[:,:1,:1])
    vol=loggauss(F[:,1:],means[:,1:],cov[:,1:,1:])
    hist=state_emission(model,x.hg,x.ht)
    p_last=v2._filter(hist,A,pi)[:,-1]
    prior=p_last@A
    one=norm(hist[:,-1]*pi)@A
    q=posterior(ll,prior)
    B=1000*E*(L[:,None]/48)**1.2
    levels=betas[:,0]+F[:,:1]*betas[:,1]
    slopes=betas[:,2]
    paths=np.maximum(0,B[:,None,:]*(levels[:,:,None]+(z-F[:,:1])[:,None,:]*slopes[None,:,None]))
    coeff=np.stack([co[s] for s in x.s])
    powers=pow_ratio(coeff,paths,np.broadcast_to(temp[:,None,:],paths.shape))
    return Path(x,model,coeff,signal,z,E,L,B,p_last,prior,one,mass,ll,level,vol,q,levels,slopes,paths,powers)

def actual_state(path,truth):
    em=state_emission(path.model,truth.g,truth.t)
    return norm(path.prior*em),norm(path.mass*em)

def keys(d):
    return d.set_index(KEYS).sort_index()

def folds():
    df=load_data(365)
    stored=keys(pd.read_csv(STUDY/'results/paired_cases.csv'))
    for cut in DEV+CHECK:
        train=prefix(df,cut)
        m=v2.fit(train)
        mass=state_train(m,train).mean(0)
        for group in (('dev',) if cut in DEV else ('v1','reserve')):
            cases,x,y=inputs_for(df,cut,group)
            p=forecast(m,x,mass)
            frame=stored.loc[[v[0] for v in cases]].reset_index()
            assert len(frame)==p.n
            ref,independent=actual_state(p,y)
            np.testing.assert_array_equal(frame.ref,ref.argmax(1))
            np.testing.assert_array_equal(frame.pred,p.pick)
            np.testing.assert_allclose(frame.Main,loss(p.pred,y.y),atol=1e-8,rtol=0)
            for name,chosen in [('NoHistory',posterior(p.ll,mass)),('YesterdayState',posterior(p.ll,p.one)),('NoVolatility',posterior(p.ll_level,p.prior))]:
                e=loss(rows(p.powers,chosen.argmax(1)),y.y)
                np.testing.assert_allclose(frame[name],e,atol=1e-8,rtol=0)
            yield cut,train,p,y,frame

def full_arrays(d=None):
    if d is None:d=load_data(365)
    f,ft,g,t,y=arrays(d)
    w=sky.recover(f,ft)
    n=len(f)//3
    dates=d.time.to_numpy()[::96].astype('datetime64[D]')
    # Annual labels are for retrospective description, not rolling prediction.
    tab=pd.read_csv(STUDY/'results/year_labels.csv')
    tab=tab.groupby('site').head(n).reset_index(drop=True)
    assert np.all(sites(d)==tab.site.values) and np.all(dates.astype(str)==tab.date.values)
    return d,f,ft,g,t,y,w,tab

if __name__=='__main__':
    n=sum(p.n for _,_,p,_,_ in folds())
    assert n==405
    print('Verified',n,'v2 cases, state labels and frozen counterfactuals')
