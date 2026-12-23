"""Generate independent synthetic scenarios on a *training-only* calendar.

A Markov chain selects daily weather. Joint normalized daily paths serve as
empirical innovations, so forecast error and sub-daily correlation survive.
State labels and source days are stored separately and never used as predictors.
"""
from common import *
from states import fit_daily, normalise
from scipy.ndimage import gaussian_filter1d

def markov_counts(z):
    a=np.eye(3)[z]
    return a[:-1].T@a[1:]

def stationary(a):
    m=np.vstack((a.T-np.eye(len(a)),np.ones(len(a))))
    return normalise(np.maximum(np.linalg.lstsq(m,np.r_[np.zeros(len(a)),1.],rcond=None)[0],0.))

class Simulator:
    def __init__(self, train):
        self.base=train[KNOWN].copy()
        self.site=sites(train)
        self.site_names=np.unique(self.site)
        f,ft,g,t,y=arrays(train)
        self.f,self.g,self.ft,self.t=f,g,ft,t
        self.n=(f>0).sum(1)
        assert np.all(self.n>0) and np.array_equal(f>0,g>0)
        self.co=physics_fit(train)
        self.err=(y-convert(self.co,self.site,g,t))/np.maximum(g/1000,.02)
        self.model,self.labels=fit_daily(train)
        self.groups={s:np.flatnonzero(self.site==s) for s in self.site_names}
        self.library=[np.flatnonzero(self.labels==j) for j in range(3)]
        counts={s:markov_counts(self.labels[ix]) for s,ix in self.groups.items()}
        pooled=normalise(sum(counts.values())+.5)
        # 12 pseudo-transitions per row limit overconfidence in short site histories.
        self.trans={s:normalise(c+12*pooled) for s,c in counts.items()}
        self.pi={s:stationary(a) for s,a in self.trans.items()}
        self.temp_center=t.mean(1)
        self.climate=np.empty_like(self.temp_center)
        for ix in self.groups.values():
            self.climate[ix]=gaussian_filter1d(self.temp_center[ix],6,mode='reflect')
