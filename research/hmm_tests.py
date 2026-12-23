"""Compare prior-only, posterior, no-memory and raw-history GBDT variants."""
from common import *
from experiment import Experiment,inputs_for
from traditional import tree_predict
from weather import Weather,crossfit
from states import observe

def run(train,x,pairs):
    for k in (3,4):
        a,b=crossfit(train,x,k)
        for mode in (('none','prior','history','site','one') if k==3 else ('history',)):
            extra=a.features(mode),b.features(mode)
            yield f'H{k}_LGB_{mode}',tree_predict('LightGBM',train,x,0,extra=extra)
            if mode=='history':
                yield f'H{k}_XGB_plus',tree_predict('XGBoost',train,x,7,extra=extra)
                yield f'H{k}_LGB_plus',tree_predict('LightGBM',train,x,1,extra=extra)

def diagnostic():
    # Post-hoc weather-state diagnostics only. These labels never reach a forecaster.
    df=load_data()
    rows=[]
    for cut in DEV:
        train=prefix(df,cut)
        full,x,z=inputs_for(df,cut,'dev')
        w=Weather(train)
        post=w.predict(x)
        labels=w.hmm.filter(observe(np.concatenate((x.hg,z.g[:,None,:]),axis=1),w.view))[0][:,-1].argmax(1)
        for name,prob in vars(post).items():
            onehot=np.eye(3)[labels]
            for key,y,p,ref in zip([v[0] for v in full],labels,prob,onehot):
                rows.append(dict(cut=cut,site=key[1],date=key[2],method=name,state=y,pred=p.argmax(),
                      correct=int(p.argmax()==y),log_loss=-np.log(max(p[y],1e-15)),
                      brier=np.square(p-ref).sum()))
    res=save(rows,'state_prediction_dev.csv')
    print(res.groupby('method')[['correct','log_loss','brier']].mean().round(4))

if __name__=='__main__':
    diagnostic()
    Experiment('state_tree').run(run)
