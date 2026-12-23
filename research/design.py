"""Inputs available at the forecast boundary, separated from all targets."""
from common import *
from dataclasses import dataclass,fields
from scipy.ndimage import uniform_filter1d

@dataclass(frozen=True)
class Input:
    s: np.ndarray
    f: np.ndarray
    ft: np.ndarray
    hf: np.ndarray
    hft: np.ndarray
    hg: np.ndarray
    ht: np.ndarray
    hy: np.ndarray

    def select(self,ix):
        return Input(*(getattr(self,c.name)[ix] for c in fields(self)))

@dataclass(frozen=True)
class Truth:
    g: np.ndarray
    t: np.ndarray
    y: np.ndarray

def train_pairs(train):
    # Each training row is a day. Never connect the end of one site to the next.
    labels=sites(train)
    ids=np.arange(7,len(labels))
    ids=ids[labels[ids]==labels[ids-7]]
    hist=ids[:,None]+np.arange(-7,0)
    f,ft,g,t,y=arrays(train)
    x=Input(labels[ids],f[ids],ft[ids],f[hist],ft[hist],g[hist],t[hist],y[hist])
    return x,Truth(g[ids],t[ids],y[ids])

def make_input(pairs):
    labels=np.array([f.site.iloc[0] for _,f in pairs])
    pred=[np.stack([f[col].to_numpy(float) for _,f in pairs]) for col in ('nwp_ghi','nwp_temp')]
    history=[np.stack(z) for z in zip(*(arrays(h) for h,_ in pairs))]
    return Input(labels,*pred,*history)

def solar(g):
    """Dimensionless scale and curve, phase, normalized daily level.
    The day length is visible in NWP. Training observations use their own mask.
    """
    n=np.maximum((g>0).sum(axis=-1),1)
    phase=(np.arange(96)-np.argmax(g>0,axis=-1)[...,None]+.5)/n[...,None]
    env=np.maximum(np.sin(np.pi*np.clip(phase,0,1)),0)**1.2*(g>0)
    scale=(n/48.)**1.2
    v=g.sum(axis=-1)/(1000*scale*np.maximum(env.sum(axis=-1),1))
    return scale,env,phase,v

def variability(g):
    return np.diff(g,n=2,axis=-1).std(axis=-1) / np.maximum(g.mean(axis=-1),1.) * np.sqrt((g>0).sum(axis=-1)/48)

def design(x,history=7,extra=None,seq=False):
    """Identical covariates for direct and irradiance-first trees."""
    f=x.f
    scale,env,ph,mu=solar(f)
    sun=(np.maximum(env,.035)*scale[:,None])*(f>0)
    v=(f/1000/scale[:,None]-mu[:,None]*env)/(env+.12)
    smooth=uniform_filter1d(v,5,axis=1,mode='nearest')
    r=variability(f)
    daily=[mu,r,mu*r,v.std(1),(f/1000/scale[:,None]).max(1),
           (x.s=='A')*1.,(x.s=='B')*1.,scale,x.ft.mean(axis=1)/25]
    points=[ph,env,x.ft/25.,v,smooth,mu[:,None]+v,
            (f/1000)/np.maximum(sun,1e-5)]
    if history:
        hm=solar(x.hg)[-1]
        fm=solar(x.hf)[-1]
        hr=variability(x.hg)
        daily.extend([hm[:,-1],hr[:,-1],hm[:,-1]-fm[:,-1]])
        if history>1:
            daily.extend([hm.mean(1),hm.std(1),hr.mean(1),(hm-fm).mean(1),
                          (x.ht-x.hft).mean(axis=(1,2))/5])
    if extra is not None:
        daily.extend(extra.T)
    X=np.stack([*points,*[np.broadcast_to(a[:,None],f.shape) for a in daily]],axis=-1)
    if seq:
        return X,sun
    return X[sun>0],sun
