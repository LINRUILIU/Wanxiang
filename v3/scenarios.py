"""Synthetic test beds for v3, specified from the first 205 days only.

Generate new training data and independent calendar years for scoring. Do not
select evaluation dates by their realized errors. Assumptions are varied jointly
to check sensitivity; these data are never additional training data for the course.
"""
from protocol import *
from increments import params,contrasts,rsp
from development import top,pow_ratio
from observed import transformed,parameters
from joint import fit_kernel
from design import Input
from scipy.special import expit
from functools import lru_cache
import sky

SPECS=('process','heavy','counter')
R=32
SYN_SEED=620390
SPAN=365

@lru_cache(maxsize=1)
def population():
    d=load_data(205)
    f,ft,g,t,y=arrays(d)
    m=v2.fit(d);w=sky.recover(f,ft)
    day=np.tile(np.arange(1,206),3)
    illum=w['env'];length=w['length']
    k0=panel.state_train(m,d)
    kb=pd.read_csv(FIX/'results/observed_states.csv').query("period=='fit'").reset_index(drop=True)
    assert np.all(kb.site==sites(d)) and np.all(kb.date==d.time.dt.strftime('%Y-%m-%d')[::96].values)
    k=kb.process_ref.values
    u,valid,tu=transformed(w,g)['actual']
    z,_,tz=transformed(w,g)['nwp']
    kernel=[]
    for j in range(3):
        a=k==j
        obj=fit_kernel(u[a],z[a],valid[a],tu[j],tz[j])
        kernel.append((obj['c'],obj['beta'],np.linalg.cholesky(obj['kf']),np.linalg.cholesky(obj['res'])))
    count=k0.reshape(3,-1,3)
    A=m[1][0][-2]
    local=panel.norm(np.einsum('sni,snj->sij',count[:,:-1],count[:,1:])+12*A)
    low,high,eps=parameters('actual')[0]
    clear=g/np.maximum(1e-6,1000*illum*(1+eps*(length-48)[:,None]/8.4))
    tc=v2.TEMP_CYCLE
    bg_f=(ft-w['proxy']-tc).mean(1)
    b,_=rsp.fit_temperature(g,t,ft,w['proxy'],illum,length,k0,tc)
    temp0=t-tc-b*clear
    bg_a=panel.weighted_mean(temp0,valid)
    B=np.column_stack((np.eye(3)[k],length-48))
    climate=np.linalg.lstsq(B,np.column_stack([bg_a,bg_f]),rcond=None)[0]
    noise=np.column_stack([bg_a,bg_f])-B@climate
    tmp=(temp0-bg_a[:,None])
    v=valid[:,1:]&valid[:,:-1]
    phi=np.corrcoef(tmp[:,:-1][v],tmp[:,1:][v])[0,1]
    thermal_sd=tmp[valid].std()
    coeff_fe=rsp.fit_power(g,t,y,sites(d))
    coeff_ls=m[0]
    power=pow_ratio(np.stack([coeff_fe[s] for s in sites(d)]),g,t)
    mask=power>.01
    dev=y/np.maximum(.01,power)-1
    daily=panel.weighted_mean(dev,mask)
    within=(dev-daily[:,None])[mask]
    angles=day*2*np.pi/365
    orbit=np.column_stack([np.ones(len(day)),np.sin(angles),np.cos(angles)])
    geom=np.linalg.lstsq(orbit,length,rcond=None)[0]
    noon=np.median(w['noon'].reshape(3,-1),axis=1)
    return dict(A=A,local=local,climate=climate,thermal=b,temp_sd=thermal_sd,temp_ar=phi,
       e0=np.linalg.cholesky(np.cov(noise.T)),tilt=w['b']/rsp.sun_scale(length),geom=geom,noon=noon,
       low=low,high=high,eps=eps,proxy=parameters('nwp')[0],daily=daily.std(),intra=within.std(),
       co_fe=np.stack([coeff_fe[s] for s in 'ABC']),co_ls=np.stack([coeff_ls[s] for s in 'ABC']),
       kernel=kernel,tu=tu,tz=tz)

def ar_noise(rng,size,phi):
    x=rng.standard_normal((size,N))
    x[:,1:]*=np.sqrt(1-phi**2)
    for j in range(1,N):x[:,j]+=phi*x[:,j-1]
    return x

def synthetic(p,seed,scenario):
    # Balanced sites. Exactly one year in train and 45 nonoverlapping 8-day
    # windows per site for evaluation. No cross-site or cross-test information.
    rng=np.random.default_rng(seed)
    width=SPAN+360
    n=width*3;day=np.tile(np.arange(1,width+1),3)
    ids=np.repeat(np.arange(3),width)
    site=np.array(list('ABC'))[ids]
    A=np.tile(p['A'][None],(3,1,1)) if scenario=='process' else p['local'].copy()
    if scenario=='heavy':
        for j in (0,2):
            rise=.5*A[:,j,2-j]
            A[:,j,2-j]+=rise
            A[:,j,j]-=rise
    k=np.empty((3,width),int)
    k[:,0]=rng.integers(3,size=3)
    u=rng.random((3,width))
    cdf=A.cumsum(2)
    for j in range(1,width):
        k[:,j]=(u[:,j,None]>cdf[np.arange(3),k[:,j-1],:2]).sum(1)
    k=k.ravel()
    az=day*2*np.pi/365
    length=np.column_stack((np.ones(n),np.sin(az),np.cos(az)))@p['geom']
    phase=(np.arange(N)-p['noon'][ids,None])/length[:,None]+.5
    env=np.where((phase>0)&(phase<1),np.sin(np.pi*np.clip(phase,0,1))**1.18,0.)
    a,z=np.zeros_like(env),np.zeros_like(env)
    for j in range(3):
        ix=k==j;size=(ix.sum(),1)
        mu,sy,_,_=p['tu'][j];mz,sz,_,_=p['tz'][j]
        c,beta,F,Rm=p['kernel'][j]
        corr=c/(sy*sz)
        if scenario=='heavy' and j==1:corr=min(.85,corr+.15)
        f0=rng.standard_normal(size)
        a0=corr*f0+np.sqrt(1-corr**2)*rng.standard_normal(size)
        if scenario=='heavy':
            tail=np.sqrt(4/rng.chisquare(6,size))
            a0*=tail;f0*=tail
        vf=rng.standard_normal((size[0],N))@F.T
        va=beta*vf+rng.standard_normal((size[0],N))@Rm.T
        z[ix]=mz+sz*f0+vf
        a[ix]=mu+sy*a0+va
    lo,hi,_=p['proxy']
    signal=lo+(hi-lo)*expit(z)
    climate=np.column_stack((np.eye(3)[k],length-48))@p['climate']
    base=climate+rng.standard_normal((n,2))@p['e0'].T
    ft=base[:,1,None]+v2.TEMP_CYCLE+signal
    f=env*((rsp.sun_scale(length)*rng.choice(p['tilt'],n))[:,None]*signal)
    clear=(p['low']+(p['high']-p['low'])*expit(a))/1000
    g=clear*env*1000*(1+p['eps']*(length-48)[:,None]/8.4)
    t=base[:,0,None]+v2.TEMP_CYCLE+p['thermal']*clear+p['temp_sd']*ar_noise(rng,n,p['temp_ar'])
    if scenario=='counter':
        # Strong negative control for the proposed temperature and power models:
        # raw NWP is conditionally unbiased and the sites have distinct responses.
        t=ft+2.5*rng.standard_normal((n,1))+.6*ar_noise(rng,n,.85)
    coef=p['co_ls' if scenario=='counter' else 'co_fe'][ids]
    y=pow_ratio(coef,g,t)
    y*=1+p['daily']*rng.standard_normal((n,1))+p['intra']*rng.standard_normal((n,N))
    y=np.clip(y,0.,1.)
    cap=np.array([8.,15.,25.])[ids]
    vals=[np.round(x,5) for x in (f,ft,g,t,y*cap[:,None])]
    obs=vals[-1]/cap[:,None]
    hist=vals[:4]+[obs]
    train=day<=SPAN
    d=pd.DataFrame(dict(site=np.repeat(site[train],N),
          time=np.tile(pd.date_range('2027-01-01',periods=SPAN*N,freq='15min'),3),
          capacity_mw=np.repeat(cap[train],N)))
    for name,v in zip(['nwp_ghi','nwp_temp','lmd_ghi','lmd_temp','power_mw'],vals):
        d[name]=v[train].reshape(-1)
    test=np.flatnonzero((day>SPAN)&((day-SPAN)%8==0))
    prior=test[:,None]+np.arange(-7,0)
    assert len(test)==135 and np.all(site[test]==site[prior[:,0]])
    x=Input(site[test],hist[0][test],hist[1][test],*(r[prior] for r in hist))
    return d,x,Truth(*[r[test] for r in hist[2:]]),k[test]

def trial(args):
    scenario,i=args
    seed=SYN_SEED+10007*i
    train,x,y,k=synthetic(population(),seed,scenario)
    base=v2.fit(train)
    p=forecast(base,x,panel.state_train(base,train).mean(0))
    m=params(train,p)
    paths=contrasts(m,p.ghat,p.z,p.q,p.env,p.length,p.x.ft,p.proxy)
    co=rsp.fit_power(*arrays(train)[2:],sites(train))
    coef=np.stack([co[s] for s in x.s])
    l0=loss(p.pred,y.y)
    records=[]
    for key,(ghi,t) in paths.items():
        for power in (False,True):
            pred=pow_ratio(coef if power else p.coeff,ghi,t)
            e=loss(pred,y.y)
            diff=l0-e
            records.append(dict(scenario=scenario,trial=i,seed=seed,n=len(e),method=('power_' if power else '')+key,
              mae=e.mean(),gain=diff.mean(),es95=top(e),tail_gain=top(l0)-top(e),
              p95=np.quantile(e,.95),max_day=e.max(),improved=(diff>1e-8).sum(),
              worse=(diff< -1e-8).sum(),worst_change=diff.min(),largest_gain=diff.max(),
              ordinary_gain=diff[p.pick==k].mean(),cloud_gain=diff[k==1].mean(),
              errors=(p.pick!=k).sum(),city_A=diff[x.s=='A'].mean(),city_B=diff[x.s=='B'].mean(),city_C=diff[x.s=='C'].mean()))
    return records

def main(jobs=3):
    from concurrent.futures import ProcessPoolExecutor
    combos=[(s,i) for i in range(R) for s in SPECS]
    if jobs>1:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            tables=list(executor.map(trial,combos,chunksize=1))
    else:tables=list(map(trial,combos))
    raw=save([row for table in tables for row in table],'sim_trials')
    acc=[]
    for (name,key),t in raw.groupby(['scenario','method']):
        acc.append(dict(scenario=name,method=key,trials=len(t),days=t.n.sum(),
              positive=(t.gain>1e-9).sum(),tail_improved=(t.tail_gain>1e-9).sum(),
              se=t.gain.std()/np.sqrt(len(t)),**t[['mae','gain','es95','tail_gain','ordinary_gain','cloud_gain','max_day','errors']].mean().to_dict()))
    report=save(acc,'sim_summary')
    print(report.pivot(index='method',columns='scenario',values=['gain','tail_gain']).round(5).to_string())

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=3)
    main(ap.parse_args().jobs)
