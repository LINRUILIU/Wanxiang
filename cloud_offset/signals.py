"""Features at the legal day-ahead boundary. No outcomes from the forecast day."""
from base import *
from sklearn.ensemble import ExtraTreesRegressor

CORE=['level','daylight','edge']
EXTRA=['spread','ramps','tilt','dawn','noon','late','scale','background','length','siteB','siteC']
HISTORY=['sun','z','gap','temp','gain','cloud','rain']
SHORT=[h+'_'+d for h in HISTORY for d in ('last','previous6')]
LONG=[h+'_lag'+str(lag) for h in HISTORY for lag in range(1,8)]


def population(train):
    """Current training prefix only. Use it to center the *history* by weather."""
    model=v2.fit(train)
    prob=panel.state_train(model,train)
    mass=prob.mean(0)
    f,ft,g,t,y=arrays(train)
    proxy,e,length,_=v2._cloud(f,ft)
    den=(e*(length[:,None]/48)**1.2).sum(1)*1000
    y_mean=(g.sum(1)/den)@prob/prob.sum(0)
    z_mean=v2._logit(proxy,*model[1][1]).mean(1)@prob/prob.sum(0)
    return model,mass,y_mean,z_mean


def inputs(p,mu_y,mu_z):
    x=p.x
    h=x.hf.shape[1]
    assert h==7
    # Only the two NWP columns and site metadata are needed for current features.
    z=p.z; b=p.B
    mean_z=z.mean(1)
    r=mean(z,b)
    tilt=(z[:,48:].mean(1)-z[:,:48].mean(1))
    features=dict(level=mean_z,daylight=r-mean_z,edge=.5*(z[:,0]+z[:,-1])-mean_z,
       spread=z.std(1),ramps=np.diff(z,axis=1).std(1),tilt=tilt,
       dawn=z[:,20:36].mean(1)-mean_z,noon=z[:,40:56].mean(1)-mean_z,
       late=z[:,60:76].mean(1)-mean_z,scale=x.f.sum(1)/(p.env*p.proxy).sum(1)/(p.length/48)**1.2,
       background=(x.ft-p.proxy).mean(1),length=p.length,siteB=(x.s=='B')*1.,siteC=(x.s=='C')*1.)
    # Look back exactly 7 complete days. Do not infer earlier conditions from day 8.
    f=x.hf.reshape(-1,N)
    ft=x.hft.reshape(-1,N)
    g=x.hg.reshape(-1,N)
    t=x.ht.reshape(-1,N)
    y=x.hy.reshape(-1,N)
    state=(panel.state_emission(p.model,g,t)*p.mass).argmax(1)
    signal,env,length,error=v2._cloud(f,ft)
    assert error.max()<.05
    sun=1000*env*(length[:,None]/48)**1.2
    den=sun.sum(1)
    z0=v2._logit(signal,*p.model[1][1])
    old_z=z0.mean(1)
    beta=p.model[1][-1][state]
    est=np.maximum(0,sun*(beta[:,0,None]+beta[:,1,None]*old_z[:,None]+beta[:,2,None]*(z0-old_z[:,None])))
    physical=panel.pow_ratio(np.repeat(p.coeff,h,axis=0),g,t)
    hist=dict(sun=g.sum(1)/den-mu_y[state],z=old_z-mu_z[state],gap=(g-est).sum(1)/den,
              temp=(t-ft).mean(1),gain=y.sum(1)/physical.sum(1)-1,
              cloud=(state==1)*1.,rain=(state==0)*1.)
    for name,values in hist.items():
        series=values.reshape(p.n,h)
        features[name+'_last']=series[:,-1]
        features[name+'_previous6']=series[:,:-1].mean(1)
        for j in range(1,h+1):
            features[name+'_lag'+str(j)]=series[:,-j]
    a=pd.DataFrame(features)
    assert np.isfinite(a.values).all()
    a['v2_energy']=p.ghat.sum(1)/b.sum(1)
    a['v2_power']=100*p.pred.mean(1)
    a['raw_f']=p.x.f.sum(1)/b.sum(1)
    a['pick']=p.pick
    a['no_history']=(panel.posterior(p.ll,p.mass)).argmax(1)
    return a


def observations(p,y):
    energy=y.g.sum(1)/p.B.sum(1)
    return pd.DataFrame(dict(actual=energy,raw_bias=energy-p.x.f.sum(1)/p.B.sum(1),
                        g_resid=energy-p.ghat.sum(1)/p.B.sum(1),
                        power_bias=100*(y.y-p.pred).mean(1),nmae=loss(p.pred,y.y)))


def regress(train,test,target,linear=(),regularized=(),penalty=1.):
    """Partially penalized least squares with fixed, sample-size-scaled shrinkage."""
    n=len(train)
    keys=[*linear,*regularized]
    y=np.asarray(target,dtype=float)
    assert len(y)==n
    x=train[keys].to_numpy(float)
    v=test[keys].to_numpy(float)
    mu=x.mean(0);sd=np.maximum(x.std(0),1e-7)
    X=np.column_stack([np.ones(n),(x-mu)/sd])
    V=np.column_stack([np.ones(len(test)),(v-mu)/sd])
    reg=np.r_[np.zeros(1+len(linear)),np.full(len(regularized),penalty*n)]
    coef=np.linalg.solve(X.T@X+np.diag(reg),X.T@y)
    return V@coef


def trees(train,test,target,cols):
    solver=ExtraTreesRegressor(n_estimators=160,min_samples_leaf=max(5,int(.06*len(train))),
                      bootstrap=False,random_state=RNG_SEED,n_jobs=1,max_features=1.)
    solver.fit(train[cols].to_numpy(),np.asarray(target))
    return solver.predict(test[cols].to_numpy())


def predict_level(train,test):
    y=train.actual
    level=pd.DataFrame(index=np.arange(len(test)))
    level['mean']=np.full(len(test),y.mean())
    level['history']=regress(train,test,y,regularized=SHORT)
    level['history_lags']=regress(train,test,y,regularized=LONG,penalty=3)
    level['daily_nwp']=regress(train,test,y,['level'])
    level['forecast']=regress(train,test,y,CORE)
    level['forecast_history']=regress(train,test,y,CORE,SHORT)
    level['forecast_lags']=regress(train,test,y,CORE,LONG,penalty=3)
    level['rich']=regress(train,test,y,CORE,EXTRA)
    level['rich_history']=regress(train,test,y,CORE,EXTRA+SHORT)
    level['nonlinear']=trees(train,test,y,CORE+EXTRA)
    level['nonlinear_history']=trees(train,test,y,CORE+EXTRA+SHORT)
    level['v2']=test.v2_energy.to_numpy()
    return level


def predict_errors(train,test):
    # Rolling residuals only. Train contains no in-sample v2 errors.
    y=train[['g_resid','power_bias']].to_numpy()
    n=len(test)
    out=dict(zero=np.zeros((n,2)),constant=np.broadcast_to(y.mean(0),(n,2)),
         history=regress(train,test,y,regularized=SHORT),
         history_lags=regress(train,test,y,regularized=LONG,penalty=3),
         forecast=regress(train,test,y,regularized=CORE+EXTRA),
         forecast_history=regress(train,test,y,regularized=CORE+EXTRA+SHORT),
         nonlinear=trees(train,test,y,CORE+EXTRA),
         nonlinear_history=trees(train,test,y,CORE+EXTRA+SHORT))
    return out
