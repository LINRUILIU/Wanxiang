"""Final development controls. Temperature and irradiance are input only in history."""
from common import *
from experiment import Experiment,inputs_for
from design import train_pairs
from mixture_tests import forecast
from traditional import learner
import analog,sky,mixture

MAIN=dict(labels='both',robust=True)
CONTROL={
    'Main':dict(point='hard'),
    'MixtureMedian':dict(point='median'),
    'ProbabilityMean':dict(point='soft'),
    'NoHistory':dict(point='hard',memory='iid'),
    'YesterdayState':dict(point='hard',memory='one'),
    'LocalTransitions':dict(point='hard',memory='site'),
    'NoVolatility':dict(point='hard',use_sd=False),
    'NoWithinDay':dict(point='hard',intraday=False),
    'NoDailyLevel':dict(point='hard',daily=False)
}

def regime_features(train,x):
    """Forecast features for each day based on a strictly earlier prefix."""
    m=mixture.fit_variant(train,**MAIN)
    w=sky.recover(x.f,x.ft)
    g,p=[],[]
    for i,(s,hg,ht,f,ft) in enumerate(zip(x.s,x.hg,x.ht,x.f,x.ft)):
        gi,pi=mixture.predict_ghi(m,s,hg,ht,f,ft,point='hard',return_prob=True,
                                   w={k:v[i:i+1] for k,v in w.items()})
        p.append(pi);g.append(gi)
    e=(w['length']/48)[:,None]**1.2*w['env']
    z=sky.logit(w['proxy'],*m['bounds'])
    mean,logsd=sky.weather_features(w,m['bounds']).T
    feats=np.stack([z,z-mean[:,None],np.broadcast_to(mean[:,None],z.shape),
                    np.broadcast_to(logsd[:,None],z.shape),
                    np.broadcast_to(np.mean(w['proxy'],1)[:,None],z.shape)],axis=-1)
    q=np.stack(p)[:,None,:2]
    return np.concatenate((feats,np.broadcast_to(q,(*z.shape,2))),axis=2),np.stack(g),e

def corrected_tree(train,x):
    # Hold back the first 30 days to initialize forecast features. Every training
    # feature set is computed with earlier data and the same seven-day interface.
    tr,truth=train_pairs(train)
    n=len(train)//(N*len(np.unique(tr.s)))
    days=np.tile(np.arange(7,n),len(np.unique(tr.s)))
    verified=days>=30
    X=np.empty((*tr.f.shape,7))
    pred=np.zeros_like(tr.f)
    env=np.zeros_like(tr.f)
    for block in np.array_split(np.arange(30,n),3):
        ix=np.isin(days,block)
        X[ix],pred[ix],env[ix]=regime_features(prefix(train,int(block[0])),tr.select(ix))
    Q,base,m=regime_features(train,x)
    ix=verified[:,None]&(env>.025)
    w=env[ix]
    co=physics_fit(train)
    for name,cols,res in [('Specialist_noHMM',5,False),('Specialist_HMM',7,False),('Specialist_residual',7,True)]:
        target=(truth.g-pred if res else truth.g)[ix]/1000/w
        model=learner('LightGBM')
        model.fit(X[ix][:,:cols],target,sample_weight=w/w.mean())
        predq=model.booster_.predict(Q[m>0][:,:cols],num_threads=2)
        out=base.copy() if res else np.zeros_like(m)
        out[m>0]+=1000*predq*m[m>0]
        yield name,convert(co,x.s,np.clip(out,0,1400),x.ft)

def run(train,x,pairs):
    m=mixture.fit_variant(train,**MAIN)
    for tag,params in CONTROL.items():
        yield tag,forecast(m,x,**params)[0]
    for k in (2,4):
        yield f'Main_K{k}',forecast(mixture.fit_variant(train,**MAIN,nstates=k),x,point='hard')[0]
    yield from corrected_tree(train,x)

def error_diagnostics():
    df=load_data()
    records=[]
    for cut in DEV:
        train=prefix(df,cut)
        full,x,z=inputs_for(df,cut,'dev')
        model=mixture.fit_variant(train,**MAIN)
        est,prob=forecast(model,x,point='hard')
        q=sky.recover(x.f,x.ft)
        feats=sky.weather_features(q,model['bounds'])
        # Independent held-day observation for state diagnostics only.
        state=model['state']
        ref=[]
        for h,t,g,u in zip(x.hg,x.ht,z.g,z.t):
            a=mixture.observations(np.vstack([h,g]),np.vstack([t,u]),model['obs'])
            e=analog.density((a-state['center'])/state['spread'],state['mu'],state['cov'])
            ref.append(analog.forward(e[None],state['A'],state['pi'])[0,-1].argmax())
        for i,(ids,*_) in enumerate(full):
            s=prob[i].argmax()
            records.append(dict(cut=ids[0],site=ids[1],date=ids[2],ref=ref[i],pred=s,
                     confidence=prob[i,s],correct=int(s==ref[i]),nwp_gain=q['b'][i],
                     feature_level=feats[i,0],increment_std=np.exp(feats[i,1]),
                     nmae=abs(est[i]-z.y[i]).mean()*100))
    res=save(records,'forecast_diagnostic_dev.csv')
    print(res.groupby('ref')[['correct','nmae']].mean())
    print(pd.crosstab(res.ref,res.pred))

if __name__=='__main__':
    Experiment('finalists').run(run)
    error_diagnostics()
