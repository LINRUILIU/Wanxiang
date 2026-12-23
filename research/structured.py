"""Training-only scenario generator preserving the observed NWP coupling.

It reuses day length and noon from a training calendar. Two independent same-
regime innovations are combined around their regime center, jointly for the
forecast cloud proxy, measured clearness, temperature and power noise.
"""
from common import *
from simulate import Simulator,SIM_SEEDS,SYN,diagnostics
import sky
import json

def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x,-30,30)))

class Coupled(Simulator):
    def __init__(self,train):
        super().__init__(train)
        self.w=sky.recover(self.f,self.ft)
        self.limit=sky.estimate_bounds(self.w,np.eye(3)[self.labels])
        self.Z=sky.logit(self.w['proxy'],*self.limit)
        self.scale=(self.w['length']/48)**1.2
        self.gain=self.w['b']/self.scale
        env=self.w['env']
        self.temp_nwp=(self.ft-sky.TEMP_CYCLE-self.w['proxy']).mean(1)-self.climate
        self.temp_obs=self.t-sky.TEMP_CYCLE-self.climate[:,None]
        self.actual=self.g/(np.maximum(env,1e-5)*self.scale[:,None]*1000)
        self.centers=[]
        for indices in self.library:
            center=[self.Z[indices].mean(),self.actual[indices][env[indices]>.08].mean(),
                    self.gain[indices].mean(),self.temp_nwp[indices].mean(),self.temp_obs[indices].mean()]
            self.centers.append(center)
        self.ix=np.arange(96)
        self.length=self.w['length']
        self.slot=self.w['noon']
        self.left=np.argmax(env>0,axis=1)

    def generate(self,seed,mode='markov'):
        assert mode in ('markov','iid')
        rng=np.random.default_rng(seed)
        count=len(self.site)
        states=np.zeros(count,int)
        for s,ix in self.groups.items():
            for j,i in enumerate(ix):
                p=self.pi[s] if mode=='iid' or j==0 else self.trans[s][states[ix[j-1]]]
                states[i]=rng.choice(3,p=p)
        F,T,G,U,noise=[np.zeros_like(self.f) for _ in range(5)]
        source=np.empty(count,int)
        second=np.empty(count,int)
        for i,k in enumerate(states):
            lib=self.library[k]
            pr=(1+.75*(self.site[lib]==self.site[i]))*np.exp(-.5*((self.length[lib]-self.length[i])/5)**2)
            a,b=rng.choice(lib,2,replace=len(lib)<2,p=pr/pr.sum())
            source[i],second[i]=a,b
            theta=rng.uniform(.20,.45)
            wa,wb=np.cos(theta),np.sin(theta)
            def pair(x,y,center=0.):
                return center+wa*(x-center)+wb*(y-center)
            # Match nearest quarter hours of local solar time. Reflect only for
            # daylight points without a donor measurement near sunrise/sunset.
            def align(j):
                ind=self.ix+int(np.rint(self.slot[j]-self.slot[i]))
                ind=np.clip(ind,0,95)
                on=self.left[j]
                off=on+self.n[j]-1
                day=np.clip(off-np.abs(ind-off),on,off)
                day=np.where(ind<on,np.minimum(2*on-ind,off),day)
                return ind,day
            j,ja=align(a)
            l,jb=align(b)
            cz,cg,cb,ct,cu=self.centers[k]
            z=pair(self.Z[a,j],self.Z[b,l],cz)
            u=self.limit[0]+(self.limit[1]-self.limit[0])*sigmoid(z)
            amp=pair(self.gain[a],self.gain[b],cb)
            clearness=pair(self.actual[a,ja],self.actual[b,jb],cg)
            env=self.w['env'][i]*self.scale[i]
            F[i]=env*amp*u
            T[i]=self.climate[i]+pair(self.temp_nwp[a],self.temp_nwp[b],ct)+sky.TEMP_CYCLE+u
            G[i]=env*1000*np.clip(clearness,.08,.84)
            U[i]=self.climate[i]+sky.TEMP_CYCLE+pair(self.temp_obs[a,j],self.temp_obs[b,l],cu)
            noise[i]=G[i]/1000*pair(self.err[a,ja],self.err[b,jb])
        Y=np.clip(convert(self.co,self.site,G,U)+noise,0.,1.)
        result=self.base.copy()
        for name,val in zip(VARS,(F,T,G,U,Y)):
            result[name]=val.ravel()
        result['power_mw']*=result.capacity_mw
        result[VARS]=result[VARS].round(5)
        labels=pd.DataFrame(dict(site=self.site,date=self.base.time.iloc[::N].dt.date.values,
                            sim_state=states,source_day_id=source,second_day_id=second))
        return result,labels

def profile(sim,d):
    f,ft,*_=arrays(d)
    w=sky.recover(f,ft)
    z=sky.weather_features(w,sim.limit)
    extra=dict(coupling_rmse=w['rmse'].mean(),coupling_p95=np.percentile(w['rmse'],95),
               nwp_proxy=z[:,0].mean(),nwp_increments=np.exp(z[:,1]).mean(),
               nwp_increments_sd=np.exp(z[:,1]).std())
    return dict(**diagnostics(sim,d),**extra)

def main(days=205):
    train=load_data(days)
    sim=Coupled(train)
    out=SYN/f'coupled{days}'
    out.mkdir(exist_ok=True,parents=True)
    rows=[dict(source='real',seed=0,**profile(sim,train))]
    for mode in ('markov','iid'):
        for seed in SIM_SEEDS:
            s,lab=sim.generate(seed,mode)
            assert s[KNOWN[:3]].equals(train[KNOWN[:3]])
            assert s.power_mw.between(0,s.capacity_mw).all() and np.isfinite(s[VARS]).all().all()
            assert not np.any(np.all(arrays(s)[2]==sim.g,axis=1))
            rows.append(dict(source=mode,seed=seed,**profile(sim,s)))
            if mode=='markov' or seed==SIM_SEEDS[0]:
                s.to_csv(out/f'{mode}_{seed}.csv.gz',index=False,float_format='%.5f',
                         compression={'method':'gzip','compresslevel':5,'mtime':1})
                lab.to_csv(out/f'{mode}_{seed}_states.csv',index=False)
        if mode=='markov':
            old=Simulator(train)
            for seed in SIM_SEEDS:
                s,_=old.generate(seed,mode)
                rows.append(dict(source='old',seed=seed,**profile(sim,s)))
    meta=dict(training_days=days,seeds=SIM_SEEDS,time_axis='training calendar replay',
              proxy_limits=sim.limit,centers=sim.centers,
              sites={s:dict(transition=sim.trans[s].tolist(),power_response=sim.co[s].tolist(),
                            pi=sim.pi[s].tolist()) for s in sim.site_names})
    (out/'parameters.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    t=save(rows,f'coupled_{days}.csv')
    print(t.groupby('source').mean().drop(columns=['seed']).T.round(5).to_string())

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--days',type=int,default=205)
    main(p.parse_args().days)
