"""Isolate station scale, thermal correction and response curve contributions."""
from protocol import *
from increments import params,contrasts,rsp
from development import overview,score,pow_ratio
from copy import copy

def run(train,p,y,t):
    model=params(train,p)
    paths=contrasts(model,p.ghat,p.z,p.q,p.env,p.length,p.x.ft,p.proxy,full=False)
    f,ft,g,temp,ratio=arrays(train)
    co=rsp.fit_power(g,temp,ratio,sites(train))
    c=copy(p)
    c.coeff=np.stack([co[s] for s in p.x.s])
    th=rsp.temperature(model[2],p.ghat,p.env,p.length,p.x.ft,p.proxy,v2.TEMP_CYCLE,p.pick)
    paths['thermal']=p.ghat,th
    del paths['risk_only']
    u=score(t,p,y,paths)
    tuned=score(t,c,y,{'power_'+k:v for k,v in paths.items()})
    for name in tuned:
        if name not in u:u[name]=tuned[name]
    u['oracle_v2']=loss(pow_ratio(p.coeff,y.g,y.t),y.y)
    u['oracle_fe']=loss(pow_ratio(c.coeff,y.g,y.t),y.y)
    return u,co,list(paths)+['power_'+k for k in paths]

def main():
    frames=[];coeff=[]
    for cut,train,pairs,obs,t in prepare('dev'):
        p=frozen(train,pairs)
        a,co,methods=run(train,p,targets(obs),t)
        frames.append(a)
        for method,c in [('v2',p.model[0]),('within',co)]:
            for site,(a0,b,d) in c.items():
                coeff.append(dict(cut=cut,method=method,site=site,eta=a0+25*b,beta=b/(a0+25*b),heat=d/b))
    save(coeff,'power_coefficients')
    u=save(pd.concat(frames,ignore_index=True),'power_days')
    overview(u,methods,'power')
    print(u.groupby('cut')[['oracle_v2','oracle_fe']].mean().round(5))

if __name__=='__main__':main()
