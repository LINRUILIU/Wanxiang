from common import *
import mixture,sky
from experiment import Experiment,inputs_for

VARIANTS={'Cloud_HMM':{},'Cloud_no_sd':dict(use_sd=False),'Cloud_iid':dict(memory='iid'),
          'Cloud_one':dict(memory='one'),'Cloud_site':dict(memory='site'),'Cloud_hard':dict(point='hard'),
          'Cloud_mean':dict(point='mean'),'Cloud_no_intra':dict(intraday=False),
          'Cloud_no_daily':dict(daily=False)}

def forecast(m,x,**kwargs):
    w=sky.recover(x.f,x.ft)
    est=[mixture.predict_ghi(m,s,hg,ht,f,ft,return_prob=True,
                        w={k:v[i:i+1] for k,v in w.items()},**kwargs)
         for i,(s,hg,ht,f,ft) in enumerate(zip(x.s,x.hg,x.ht,x.f,x.ft))]
    g,p=map(np.stack,zip(*est))
    return convert(m['co'],x.s,g,x.ft),p

def run(train,x,pairs):
    m=mixture.fit(train)
    print('NWP cloud means',m['means'].round(3).tolist(),'response slopes',m['betas'].round(3).tolist())
    for key,v in VARIANTS.items():
        yield key,forecast(m,x,**v)[0]
    for key,config in [('Cloud_fixed',dict(bounds='fixed')),('Cloud_H4',dict(nstates=4)),
                       ('Cloud_T',dict(labels='temperature'))]:
        yield key,forecast(mixture.fit_variant(train,**config),x)[0]

def state_accuracy():
    labels=pd.read_csv(OUT/'state_prediction_dev.csv')
    labels=labels.loc[labels.method=='static'].set_index(['cut','site','date']).state
    df=load_data()
    rows=[]
    for cut in DEV:
        m=mixture.fit(prefix(df,cut))
        full,x,z=inputs_for(df,cut,'dev')
        for key in ('Cloud_HMM','Cloud_no_sd','Cloud_iid','Cloud_one','Cloud_site'):
            _,prob=forecast(m,x,**VARIANTS[key])
            for (ids,*_),p in zip(full,prob):
                ref=labels.loc[ids]
                rows.append(dict(cut=cut,site=ids[1],date=ids[2],method=key,state=ref,
                           pred=p.argmax(),correct=int(ref==p.argmax()),brier=((np.eye(3)[ref]-p)**2).sum(),
                           log_loss=-np.log(max(1e-15,p[ref])),p0=p[0],p1=p[1],p2=p[2]))
    r=save(rows,'cloud_state_dev.csv')
    print(r.groupby('method')[['correct','brier','log_loss']].mean().round(4))

if __name__=='__main__':
    Experiment('mixture').run(run)
    state_accuracy()
