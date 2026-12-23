"""Infer daily regimes from measured weather. All state fitting is prefix-local."""
from common import *
from dataclasses import dataclass
import logging
from itertools import groupby
from hmmlearn.hmm import GaussianHMM
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

VIEWS = ("relative", "absolute", "level", "forecast", "seasonal")
SEEDS = (17, 47, 89, 131)
logging.getLogger("hmmlearn.base").setLevel(logging.ERROR)

def level(g):
    n = np.maximum((g>0).sum(axis=-1), 1.)
    return g.sum(axis=-1)/(n*n*np.sqrt(n/48))

def rough(g):
    return np.diff(g, n=2, axis=-1).std(axis=-1) / np.maximum(g.mean(axis=-1),1.)

def observe(g, view='relative'):
    """Intensity and frequency of rapid cloud fluctuations after a daylength adjustment."""
    z = level(g)
    if view == 'level':
        return z[...,None]
    v = rough(g)
    if view == 'seasonal':
        # Sensitivity check after the 4th component split the smooth days by season.
        ratio = np.maximum((g>0).sum(axis=-1), 1.)/48
        z = z*ratio**.3
        v = v*np.sqrt(ratio)
    if view == 'absolute':
        v = v*z*np.sqrt((g>0).sum(axis=-1)/48)
    return np.stack((z,np.log(np.maximum(v,1e-6))),axis=-1)

def observations(d,view):
    f,_,g,_,_ = arrays(d)
    return observe(f if view=='forecast' else g,view)

def normalise(p):
    return p / np.maximum(p.sum(axis=-1,keepdims=True),1e-300)

@dataclass
class Regimes:
    loc: np.ndarray
    scale: np.ndarray
    means: np.ndarray
    cov: np.ndarray
    transition: np.ndarray
    start: np.ndarray
    pi: np.ndarray
    loglik: float
    seed: int
    bic: float
    init_ari: float
    low_mass: float
    converged: bool

    def emit(self, x):
        z=(x-self.loc)/self.scale
        logp = np.stack([multivariate_normal.logpdf(z.reshape(-1,z.shape[-1]),m,c)
                         for m,c in zip(self.means,self.cov)],axis=-1)
        return logp.reshape(z.shape[:-1]+(len(self.pi),))-np.log(self.scale).sum()

    def filter(self, x,prior=None):
        """Forward-only. Shape of x is (..., sequence length, feature count)."""
        a = self.pi if prior is None else prior
        post, scores = [], []
        for v in np.moveaxis(self.emit(x), -2, 0):
            w = v+np.log(np.maximum(a,1e-300))
            lp = logsumexp(w,axis=-1)
            scores.append(lp)
            p = np.exp(w-lp[...,None])
            post.append(p)
            a = p @ self.transition
        return np.stack(post,axis=-2),np.stack(scores,axis=-1)

    def labels(self, x, lengths):
        post = [self.filter(xx)[0] for xx in np.split(x,np.cumsum(lengths)[:-1])]
        return np.concatenate(post).argmax(-1)

def fit_regimes(x, lengths, k=3, memory=True, seeds=SEEDS):
    mu,sd = x.mean(axis=0),np.maximum(x.std(axis=0),1e-8)
    z=(x-mu)/sd
    n,p=z.shape
    fits=[]
    for seed in seeds if k>1 else seeds[:1]:
        if memory:
            model=GaussianHMM(k,covariance_type='full',random_state=seed,n_iter=480,tol=.001,
                              implementation='log',transmat_prior=1.05,startprob_prior=1.05,
                              covars_prior=.02,covars_weight=p+1)
            model.fit(z,lengths)
            ll,prob=model.score_samples(z,lengths)
            tr,st,cov=model.transmat_,model.startprob_,model.covars_
            par=k*k-1
            converged=model.monitor_.iter < model.n_iter
        else:
            model=GaussianMixture(k,covariance_type='full',random_state=seed,reg_covar=1e-4,
                                  max_iter=700,tol=1e-5).fit(z)
            ll,prob=model.score(z)*n,model.predict_proba(z)
            st,cov=model.weights_,model.covariances_
            tr=np.tile(st,(k,1))
            par=k-1
            converged=model.converged_
        order=model.means_[:,0].argsort()
        pi=prob.mean(0)[order]
        bic=(par+k*p*(p+3)//2)*np.log(n)-2*ll
        fits.append((Regimes(mu,sd,model.means_[order],cov[order],tr[order][:,order],
                             st[order],pi,ll,seed,bic,1.,pi.min(),converged),prob.argmax(-1)))
    best,label=max(fits,key=lambda q:q[0].loglik)
    best.init_ari=np.mean([adjusted_rand_score(label,b) for _,b in fits])
    return best

def fit_daily(d,view='relative',k=3,seeds=SEEDS):
    x=observations(d,view)
    lens=(d.groupby("site").size()//N).to_numpy()
    model=fit_regimes(x,lens,k,True,seeds)
    return model,model.labels(x,lens)

def hold(model,x,cut):
    # Each target is scored from the 7 previous observations, with a fresh prior.
    seq=np.stack([x[:,d-7:d+1] for d in range(cut+7,cut+32)],axis=1)
    _,ll=model.filter(seq)
    return ll[...,-1]

def runs(x):
    return [(int(k),len(list(g))) for k,g in groupby(x)]

def scan():
    d=load_data()
    rows=[]
    centers=[]
    for view in VIEWS:
        allx=observations(d,view).reshape(3,205,-1)
        for cut in (*DEV,205):
            x=allx[:,:cut].reshape(-1,allx.shape[-1])
            for k in range(1,7):
                for memory in (False,True):
                    m=fit_regimes(x,[cut]*3,k,memory)
                    item=dict(view=view,cut=cut,model='HMM' if memory else 'GMM',k=k,
                              bic=m.bic,seed=m.seed,init_ari=m.init_ari,min_share=m.low_mass,converged=m.converged)
                    if cut!=205:
                        ll=hold(m,allx,cut)
                        item.update(log_score=ll.mean(),**dict(zip(['A','B','C'],ll.mean(1))))
                    else:
                        for state in range(k):
                            centers.append(dict(view=view,model=item['model'],k=k,rank=state,
                                strength=m.means[state,0]*m.scale[0]+m.loc[0],share=m.pi[state],
                                self_p=m.transition[state,state],
                                rough_geomean=np.exp(m.means[state,1]*m.scale[1]+m.loc[1]) if x.shape[1]>1 else None))
                    rows.append(item)
        t=save(rows,"order.csv")
        print(view,t[t.view==view].groupby(['model','k']).agg(
            cv=('log_score','mean'),ari=('init_ari','mean'),min_share=('min_share','min')).round(4).to_string(), flush=True)
    save(centers,'order_centers.csv')
    return t

def inspect_states(d):
    m,label=fit_daily(d)
    f,ft,g,t,y=arrays(d)
    l=sites(d)
    per=pd.DataFrame(dict(site=l,date=d.time.iloc[::N].dt.date.values,state=label,
                         obs=level(g),vol=rough(g),nwp=level(f),nwp_vol=rough(f),
                         temp_error=(ft-t).mean(axis=1),power=y.mean(axis=1)))
    save(per,'inferred_development.csv')
    _,z4=fit_daily(d,k=4)
    season=per.assign(state4=z4,n=(f>0).sum(1),day=d.time.iloc[::N].dt.dayofyear.values)
    save(season.groupby("state4").agg(count=("state","size"),day=("day","mean"),
             length=("n","mean"),strength=("obs","mean"),rough=("vol","mean")).reset_index(),
             "four_states.csv")
    transitions=[]
    summary=[]
    for site in ['pooled',*np.unique(l)]:
        idx=l==site if site!='pooled' else np.ones(len(l),bool)
        blocks=[b.state.to_numpy() for _,b in per[idx].groupby('site')]
        r=sum([runs(b) for b in blocks],[])
        freq=sum(np.eye(3)[b[:-1]].T @ np.eye(3)[b[1:]] for b in blocks)
        _,own=fit_daily(d.loc[d.site==site]) if site!='pooled' else (m,label)
        ari=adjusted_rand_score(label[idx],own)
        for k in range(3):
            dist=[n for c,n in r if c==k]
            b=per[idx & (label==k)]
            summary.append(dict(site=site,state=k,count=len(b),share=len(b)/idx.sum(),
                    strength=b.obs.mean(),rough=b.vol.mean(),forecast=b.nwp.mean(),
                    forecast_sd=b.nwp.std(),days_per_run=np.mean(dist),longest=max(dist),site_ari=ari))
            transitions.append(dict(site=site,state=k,**dict(zip(['low','mixed','high'],normalise(freq)[k]))))
    a=save(summary,'state_description.csv')
    b=save(transitions,'transitions.csv')
    print(a.round(3).to_string(index=False));print(b.round(3).to_string(index=False))
    sensitivity=[]
    for v in VIEWS:
        _,labels=fit_daily(d,v)
        sensitivity.append({'view':v,'ari_to_relative':adjusted_rand_score(label,labels)})
    save(sensitivity,'sensitivity.csv')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--summary-only',action='store_true')
    if not p.parse_args().summary_only:
        scan()
    inspect_states(load_data())
