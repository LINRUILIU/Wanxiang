"""Counterfactual repeated outcomes for the same fixed public forecasts.

Weather and power parameters for this check are fixed at day 205. Evaluation
uses v2's actual rolling decisions, forecast vectors and known capacity only.
Conditional simulations deliberately assume fresh independent day shocks.
"""
from base import *
from day_memory import parameters_for
from response import fit_power
import gaussian as gj

METHODS=['shared_general','pooled_additive','pooled_general','smooth_general']
DRAWS=2048
ACTIVE=['power_bias','energy_error','nmae']


def climate(x,s,L,bg):
    return np.column_stack([np.eye(3)[x],L-48,bg,s=='B',s=='C'])


def fit_nuisance(train=None,k=None,par=None):
    if train is None:train=load_data(START)
    f,ft,g,t,y=arrays(train)
    s=sites(train); w=sky.recover(f,ft)
    if k is None:
        k=descriptive().k[descriptive().day<=START]
        assert np.all(s==descriptive().site[descriptive().day<=START])
    A,B,amp=parameters('actual')[0] if par is None else par
    h=w['env']>.04
    env=w['env']*1000*(1+amp*(w['length'][:,None]-48)/8.4)
    x=g/np.maximum(env,1.e-7)
    r=t-sky.TEMP_CYCLE
    dx=(x-mean(x,h)[:,None])[h]
    dt=(r-mean(r,h)[:,None])[h]
    beta=(dx@dt)/(dx@dx)
    background=mean(r-beta*x,h)
    X=climate(k,s,w['length'],(ft-w['proxy']).mean(1))
    theta=np.linalg.lstsq(X,background,rcond=None)[0]
    temperature=r-beta*x-background[:,None]
    # Actual short temperature residual matters only when the sun is up.
    valid=h[:,1:]&h[:,:-1]
    phi=corr(temperature[:,1:][valid],temperature[:,:-1][valid])
    sd=temperature[h].std()
    co=fit_power(g,t,y,s)
    physical=panel.pow_ratio(np.stack([co[v] for v in s]),g,t)
    keep=physical>.01
    eps=y/np.maximum(.01,physical)-1.
    gain=mean(eps,keep)
    residual=(eps-gain[:,None])[keep]
    return dict(thermal=beta,climate=theta.tolist(),bg_sd=(background-X@theta).std(),thermal_ar=phi,
             thermal_sd=sd,gain_sd=gain.std(),point_sd=residual.std(),power={a:b.tolist() for a,b in co.items()},
             gain_temp_corr=corr(gain,background-X@theta),train_days=len(train)//(3*N))


def observations():
    """Keys and measurements are separated from the unconditional forecast path."""
    t=load('cloud_forward')
    t=t[t.cut>=START].reset_index(drop=True)
    pairs,obs=pv.split(load_data(365),t)
    x=make_input(pairs)
    assert not (t.pick!=1).any() and set(t.cut)==set(CHECK)
    with np.load(ASSESSED/'forecasts.npz',allow_pickle=False) as book:
        ids=pd.MultiIndex.from_arrays(book['keys'].T)
        row=ids.get_indexer(pd.MultiIndex.from_frame(t[KEYS].astype(str)))
        assert min(row)>=0 and (book['chosen'][row]==1).all()
        base=book['v2'][row]
        base_g=book['g2'][row]
    return t[KEYS],x,base,base_g,targets(obs)


def forward_input(x):
    w=sky.recover(x.f,x.ft)
    low,high,_=parameters('nwp')[0]
    assert np.all((w['proxy']>low)&(w['proxy']<high))
    z=np.log((w['proxy']-low)/(high-w['proxy']))
    return w,z


def paths(model,z):
    t,c,o=model
    mu,K=gj.kernel(t,c,o)
    O=np.linalg.solve(K[N:,N:],K[N:,:N])
    V=K[:N,:N]-K[:N,N:]@O
    return mu[:N]+(z-mu[N:])@O,np.linalg.cholesky(V)


def statistics(gap,y,point):
    ranks=np.quantile(gap,[.025,.05,.5,.95,.975])
    return dict(predicted_bias=gap.mean(),bias_var=gap.var(ddof=1),q025=ranks[0],q05=ranks[1],
        q50=ranks[2],q95=ranks[3],q975=ranks[4],solar_cond_var=y.var(ddof=1),expected_nmae=point.mean())


def simulate(x,base,base_g,nuisance,name,n_draws=DRAWS):
    """Inputs contain no forecast-day measurements or retrospective labels."""
    k=np.ones(len(x.s),int)
    w,z=forward_input(x)
    theta=parameters_for(name,'fit')[1]
    loc,L=paths(theta,z)
    cold=climate(k,x.s,w['length'],(x.ft-w['proxy']).mean(1))@nuisance['climate']
    A,B,amp=parameters('actual')[0]
    den=1000*(w['env']*(w['length'][:,None]/48)**1.2).sum(1)
    solar=1000*w['env']*(1+amp*(w['length'][:,None]-48)/8.4)
    T=np.linalg.cholesky(nuisance['thermal_ar']**LAG)
    n=len(x.s)
    arrays0={a:np.empty((n,n_draws)) for a in ACTIVE}
    records=[]
    rng=np.random.default_rng(RNG_SEED+288)
    for i,site in enumerate(x.s):
        latent=loc[i]+rng.standard_normal((n_draws,N))@L.T
        transmission=(A+(B-A)*expit(latent))*.001
        g=solar[i]*transmission
        arrays0['energy_error'][i]=(g-base_g[i]).sum(1)/den[i]
        temperature=cold[i]+sky.TEMP_CYCLE+nuisance['thermal']*transmission
        delta=nuisance['bg_sd']*rng.standard_normal((n_draws,1))
        delta=delta+nuisance['thermal_sd']*(rng.standard_normal((n_draws,N))@T.T)
        c0,c1,c2=nuisance['power'][site]
        irradiance=.001*g
        conditional=irradiance*(c0+c1*temperature+c2*irradiance)
        gain=nuisance['gain_sd']*rng.standard_normal((n_draws,1))
        multiplier=1.+gain+nuisance['point_sd']*rng.standard_normal((n_draws,N))
        power=np.clip((conditional+irradiance*c1*delta)*multiplier,0,1)
        arrays0['power_bias'][i]=100*(power-base[i]).mean(1)
        arrays0['nmae'][i]=100*abs(power-base[i]).mean(1)
        # Score an estimated conditional median on disjoint random paths.
        j=n_draws//2
        ref=np.median(power[:j],axis=0)
        med=100*abs(power[j:]-ref).mean(1)
        regret=arrays0['nmae'][i,j:]-med
        # Quantify finite median estimation noise by the expected first-order size.
        records.append(dict(**statistics(arrays0['power_bias'][i],100*conditional.mean(1),
                         arrays0['nmae'][i]),energy_var=arrays0['energy_error'][i].var(ddof=1),
              energy_mean=arrays0['energy_error'][i].mean(),median_loss=med.mean(),median_gain=regret.mean(),
              gain_mc_var=regret.var(ddof=1)/len(regret)))
    return pd.DataFrame(records),arrays0,den


def score(t,daily,sim,den,base,base_g,y,name):
    actual=100*(y.y-base).mean(1)
    daily['actual_bias']=actual
    daily['actual_nmae']=loss(base,y.y)
    daily['actual_energy']=(y.g-base_g).sum(1)/den
    daily['model']=name
    u=pd.concat([t,daily],axis=1)
    summary=dict(model=name,n=len(u),draws=sim['power_bias'].shape[1])
    for label,measured,generated in [
         ('bias_mae',abs(actual).mean(),abs(sim['power_bias']).mean(0)),
         ('rmse',np.sqrt((actual**2).mean()),np.sqrt((sim['power_bias']**2).mean(0))),
         ('nmae',u.actual_nmae.mean(),sim['nmae'].mean(0)),
         ('worst',u.actual_nmae.max(),sim['nmae'].max(0)),
         ('energy_rmse',np.sqrt((u.actual_energy**2).mean()),np.sqrt((sim['energy_error']**2).mean(0)))]:
        low,high=interval(generated)
        summary.update({label+'_obs':measured,label+'_mean':generated.mean(),
                     label+'_lo':low,label+'_hi':high,label+'_rank':(generated<measured).mean()})
    n=len(u)
    var=u.bias_var.mean()
    mean_sq=(u.predicted_bias**2).mean()-var/summary['draws']
    noise=var/(var+mean_sq)
    e=actual-u.predicted_bias.to_numpy()
    summary.update(mean_sq=mean_sq,cond_var=var,modeled_noise_fraction=noise,
         weather_share=u.solar_cond_var.mean()/var,
         cond_sd=np.sqrt(var),std_resid=np.std(e/np.sqrt(u.bias_var)),
         observed_90=((u.actual_bias>=u.q05)&(u.actual_bias<=u.q95)).mean(),
         observed_95=((u.actual_bias>=u.q025)&(u.actual_bias<=u.q975)).mean(),
         sign_accuracy=(u.predicted_bias*u.actual_bias>0).mean(),
         observed_mean_r2=1-(e*e).sum()/(actual*actual).sum(),
         conditional_median_gain=u.median_gain.mean(),gain_mc_se=np.sqrt(u.gain_mc_var.sum())/n)
    return u,summary


def main():
    nuisance=fit_nuisance()
    dump(nuisance,'nuisance')
    t,x,b,bg,truth=observations()
    observed=load('cloud_forward').query('cut>=205').reset_index(drop=True)
    assert t[KEYS].equals(observed[KEYS])
    results=[];days=[]
    for name in METHODS:
        d,s,den=simulate(x,b,bg,nuisance,name)
        u,row=score(t,d,s,den,b,bg,truth,name)
        np.testing.assert_allclose(u.actual_bias,observed.power_bias,rtol=0,atol=1e-9)
        np.testing.assert_allclose(u.actual_energy,observed.g_resid,rtol=0,atol=1e-9)
        results.append(row);days.append(u)
    save(pd.concat(days,ignore_index=True),'conditional_days')
    print(save(results,'conditional_summary').set_index('model').T.round(5).to_string())


if __name__=='__main__':main()
