"""Generate independent synthetic scenarios on a *training-only* calendar.

A Markov chain selects daily weather. Joint normalized daily paths serve as
empirical innovations, so forecast error and sub-daily correlation survive.
State labels and source days are stored separately and never used as predictors.
"""
from common import *
from states import fit_daily,level,rough,normalise,runs
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample
import json

SIM_SEEDS=(817,1201,2309)
SYN=HERE/'synthetic'

def markov_counts(z):
    a=np.eye(3)[z]
    return a[:-1].T@a[1:]

def stationary(a):
    m=np.vstack((a.T-np.eye(len(a)),np.ones(len(a))))
    return normalise(np.maximum(np.linalg.lstsq(m,np.r_[np.zeros(len(a)),1.],rcond=None)[0],0.))

def remap(x, n, j):
    # Solar curves approach zero at both ends. A Fourier remap preserves much
    # more sub-hour variability than first-order interpolation.
    return x if j==n else resample(x,n)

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
        self.weather=self.temp_center-self.climate
        self.paths=[]
        for i in range(len(f)):
            use=f[i]>0
            scale=(self.n[i]/48)**1.2
            x=np.stack([f[i,use],g[i,use]])/scale
            env=np.sin((np.arange(self.n[i])+.5)*np.pi/self.n[i])**1.2
            self.paths.append((x,x-env[None,:]*x.sum(1,keepdims=True)/env.sum()))

    def generate(self,seed,mode="markov"):
        assert mode in ('markov','iid')
        rng=np.random.default_rng(seed)
        state=np.zeros(len(self.site),int)
        for s,ix in self.groups.items():
            for j,i in enumerate(ix):
                p=self.pi[s] if mode=='iid' or j==0 else self.trans[s][state[ix[j-1]]]
                state[i]=rng.choice(3,p=p)
        F,T,G,U,noise=[np.zeros_like(self.f) for _ in range(5)]
        source=np.zeros_like(state)
        second=np.zeros_like(state)
        for i,k in enumerate(state):
            n=self.n[i]
            indices=self.library[k]
            prob=np.exp(-.5*((self.n[indices]-n)/6)**2)
            prob*=1+.8*(self.site[indices]==self.site[i])
            a,b=rng.choice(indices,2,replace=(len(indices)<2),p=normalise(prob))
            source[i]=a
            second[i]=b
            mask=self.f[i]>0
            scale=(n/48)**1.2*rng.lognormal(-.0002,.02)
            # Keep the paired donor's level. Inject a second paired, zero-sum
            # shape with 0.20 RMS weight, normalized to keep residual variance.
            for v,out in enumerate((F,G)):
                x=remap(self.paths[a][0][v],n,self.n[a])
                u=remap(self.paths[a][1][v],n,self.n[a])
                w=remap(self.paths[b][1][v],n,self.n[b])
                new=x+(np.sqrt(.96)-1)*u+.2*w
                out[i,mask]=np.maximum(np.maximum(.08*x,.01),new)*scale
            # Draw the weather component jointly with intraday temperature and its forecast.
            shift=self.climate[i]+self.weather[a]+rng.normal(0,.3)-self.temp_center[a]
            T[i],U[i]=self.ft[a]+shift,self.t[a]+shift
            noise[i,mask]=remap(self.err[a,self.f[a]>0],n,self.n[a])*G[i,mask]/1000
        Y=np.clip(convert(self.co,self.site,G,U)+noise,0.,1.)
        result=self.base.copy()
        for name,val in zip(VARS,(F,T,G,U,Y)):
            result[name]=val.ravel()
        result['power_mw']*=result.capacity_mw
        labels=pd.DataFrame(dict(site=self.site,date=self.base.time.iloc[::N].dt.date.values,
                              sim_state=state,source_day_id=source,second_day_id=second))
        return result,labels

def diagnostics(sim,df):
    f,ft,g,t,y=arrays(df)
    l=sites(df)
    n=len(np.unique(l))
    ll=level(g)
    def lag(z):
        x=z.reshape(n,-1)
        x=x-x.mean(axis=1,keepdims=True)
        return np.corrcoef(x[:,:-1].ravel(),x[:,1:].ravel())[0,1]
    # Re-infer the synthetic states with the same trained observer as on the real path.
    from states import observations
    z=sim.model.labels(observations(df,'relative'),[len(f)//n]*n).reshape(n,-1)
    rt=np.array([a for b in z for _,a in runs(b)])
    m=f>0
    dx=np.diff(g,axis=1)
    dm=m[:,1:]&m[:,:-1]
    err=f-g
    di=dict(level=ll.mean(),level_sd=ll.std(),lag1_level=lag(ll),rough=rough(g).mean(),
             lag1_temp=lag(t.mean(1)),temperature_sd=t.mean(1).std(),
             runs_mean=rt.mean(),runs_p90=np.percentile(rt,90),nwp_obs_corr=np.corrcoef(level(f),ll)[0,1],
             daylight_ghi_mae=np.abs(err[m]).mean(),daylight_temp_mae=np.abs(ft[m]-t[m]).mean(),
             ramp_p90=np.percentile(abs(dx[dm]),90),
             lag15_error_corr=np.corrcoef(err[:,:-1][dm],err[:,1:][dm])[0,1],
             power_ratio=y.mean(),power_nmae=abs(y-convert(sim.co,l,g,t)).mean()*100)
    for i in range(3):
        di[f'share_{i}']=(z==i).mean()
        di[f'persist_{i}']=((z[:,:-1]==i)&(z[:,1:]==i)).sum()/max(1,(z[:,:-1]==i).sum())
    return di

def main(days=205):
    train=load_data(days)
    sim=Simulator(train)
    out=SYN/f'days{days}'
    out.mkdir(exist_ok=True,parents=True)
    rows=[dict(source='real',seed=0,**diagnostics(sim,train))]
    for mode in ('markov','iid'):
        for seed in SIM_SEEDS:
            s,lab=sim.generate(seed,mode)
            assert s[KNOWN[:3]].equals(train[KNOWN[:3]])
            assert s.power_mw.between(0,s.capacity_mw).all() and np.isfinite(s[VARS]).all().all()
            assert not np.any(np.all(arrays(s)[2]==sim.g,axis=1))
            rows.append(dict(source=mode,seed=seed,**diagnostics(sim,s)))
            if mode=='markov' or seed==SIM_SEEDS[0]:
                s.to_csv(out/f'{mode}_{seed}.csv.gz',index=False,float_format='%.6f',
                         compression={'method':'gzip','compresslevel':5,'mtime':1})
                lab.to_csv(out/f'{mode}_{seed}_states.csv',index=False)
    meta=dict(training_days=days, seeds=SIM_SEEDS, time_axis='training calendar replay', 
              sites={s:dict(transition=sim.trans[s].tolist(),power_response=sim.co[s].tolist(),
                              pi=sim.pi[s].tolist()) for s in sim.site_names})
    (out/'parameters.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    t=save(rows,f'simulation_{days}.csv')
    print(t.groupby('source').mean().drop(columns=['seed']).T.round(4).to_string())

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--days',type=int,default=205)
    main(p.parse_args().days)
