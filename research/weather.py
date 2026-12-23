"""Causal weather posteriors with cross-fitted training features.

Measured daily states are inferred on calibration dates only. Query likelihoods
are estimated from NWP, never from any query's actual day. All sites are separate
sequences. Date-block cross-fitting also breaks transitions at every held-out gap.
"""
from common import *
from states import observe,fit_regimes,normalise
from design import train_pairs,solar,variability
from dataclasses import dataclass

def nwp_describe(f):
    z=solar(f)[-1]
    r=variability(f)
    return np.stack([z,np.log(.025+r)],axis=-1)

def kernel(d,Q,bw=(.072,.54)):
    u=(Q[:,None,:]-d[None,:,:])/np.asarray(bw)
    w=-.5*np.square(u).sum(-1)
    return np.exp(w-w.max(axis=1,keepdims=True))

def segs(sites,dates):
    cuts=(sites[1:]!=sites[:-1]) | (np.diff(dates)!=np.timedelta64(1,'D'))
    return np.diff(np.r_[0,np.flatnonzero(cuts)+1,len(sites)])

@dataclass
class Post:
    static: np.ndarray
    prior: np.ndarray
    posterior: np.ndarray
    iid: np.ndarray
    local: np.ndarray
    yesterday: np.ndarray

    def features(self,mode):
        if mode=='none':return self.iid[:,:-1]
        if mode=='prior':return self.prior[:,:-1]
        if mode=='history':return np.column_stack([self.prior[:,:-1],self.posterior[:,:-1]])
        if mode=='site':return np.column_stack([self.prior[:,:-1],self.local[:,:-1]])
        if mode=='one':return self.yesterday[:,:-1]
        raise ValueError(mode)

class Weather:
    def __init__(self,train,k=3,view="seasonal"):
        self.view=view
        self.s=sites(train)
        self.dates=train.time.to_numpy()[::96].astype("datetime64[D]")
        self.k=k
        self.f,_,self.g,_,_=arrays(train)
        z=observe(self.g,view)
        lens=segs(self.s,self.dates)
        self.hmm=m=fit_regimes(z,lens,k=k,seeds=(17,47,89))
        p=np.concatenate([m.filter(a)[0] for a in np.split(z,np.cumsum(lens)[:-1])])
        self.memberships=p
        self.pi=p.mean(0)
        self.nwp=nwp_describe(self.f)
        self.A={}
        valid=(self.s[:-1]==self.s[1:]) & (np.diff(self.dates)==np.timedelta64(1,'D'))
        for s in np.unique(self.s):
            ix=valid&(self.s[:-1]==s)
            trans=p[:-1][ix].T@p[1:][ix]
            self.A[s]=normalise(trans+24*m.transition)

    def priors(self,x):
        z=observe(x.hg,self.view)
        p=self.hmm.filter(z)[0][:,-1]
        prior=p@self.hmm.transition
        local=np.einsum('bi,bij->bj',p,np.stack([self.A[s] for s in x.s]))
        last=self.hmm.filter(z[:,-1:])[0][:,0]@self.hmm.transition
        return prior,local,last

    def predict(self,x):
        prior,local,last=self.priors(x)
        w=kernel(self.nwp,nwp_describe(x.f))
        # Empirical conditional density p(NWP | state); Bayes update with history.
        lik=w@self.memberships/np.maximum(self.pi,1e-10)
        return Post(np.tile(self.pi,(len(x.f),1)),prior,normalise(lik*prior),
                    normalise(lik*self.pi),normalise(lik*local),normalise(lik*last))

def crossfit(train,x,k=3):
    tr,_=train_pairs(train)
    ds=train.time.to_numpy()[::N].astype('datetime64[D]')
    ids=np.flatnonzero(np.tile(np.arange(len(np.unique(ds))),len(np.unique(sites(train))))>=7)
    dates=ds[ids]
    assert np.array_equal(sites(train)[ids],tr.s)
    oof={key:np.full((len(dates),k),np.nan) for key in Post.__annotations__}
    for block in np.array_split(np.unique(dates),4):
        mask=np.isin(dates,block)
        select=~np.isin(ds,block)
        assert not np.intersect1d(ds[select],dates[mask]).size
        other=train.loc[np.repeat(select,N)]
        model=Weather(other,k=k)
        pred=model.predict(tr.select(mask))
        for name,v in oof.items():
            v[mask]=getattr(pred,name)
    assert all(np.isfinite(v).all() for v in oof.values())
    return Post(**oof),Weather(train,k=k).predict(x)
