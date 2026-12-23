"""Use fixed training prefixes. Only the scorer has access to test truths."""
from common import *
from design import make_input,Truth
from time import perf_counter

def inputs_for(df,cut,group):
    test=list(cases(df,cut,group))
    xy=[(h,f) for _,h,f,_ in test]
    x=make_input(xy)
    truth=Truth(*arrays(pd.concat([b for *_,b in test],ignore_index=True))[2:])
    return test,x,truth

def score(pred,y):
    if pred.shape!=y.shape or not np.isfinite(pred).all():
        raise ValueError('Expected finite 96-step predictions for all cases')
    return np.abs(pred-y).mean(axis=-1)*100

class Experiment:
    def __init__(self,tag,group='dev'):
        self.tag=tag
        self.group=group
        self.rows=[]
        self.durations=[]
        self.raw=[]
        self.check=group!='dev'

    def run(self,runner):
        df=load_data(365 if self.check else 205)
        for cut in CHECK if self.check else DEV:
            train=prefix(df,cut)
            full,x,truth=inputs_for(df,cut,self.group)
            pairs=[(h,f) for _,h,f,_ in full]
            ids=[key for key,*_ in full]
            itr=iter(runner(train,x,pairs))
            fold={}
            while True:
                st=perf_counter()
                try: name,pred=next(itr)
                except StopIteration: break
                elapsed=perf_counter()-st
                loss=score(np.asarray(pred),truth.y)
                if name in fold:
                    raise ValueError('duplicate method '+name)
                fold[name]=loss.mean()
                self.durations.append(dict(cut=cut,method=name,seconds=elapsed))
                for (k,s,dt),a in zip(ids,loss):
                    self.rows.append(dict(cut=k,site=s,date=dt,method=name,nmae=a))
            table=save(self.rows,self.tag+'_'+self.group+'.csv')
            save(self.durations,self.tag+'_'+self.group+'_time.csv')
            print(cut,' '.join(f'{k}={v:.3f}' for k,v in fold.items()),flush=True)
        summ=table.pivot_table(index='method',columns='cut',values='nmae')
        summ['mean']=summ.mean(axis=1)
        print(summ.sort_values('mean').round(4).to_string(),flush=True)
        return table

def offline(module,train,pairs):
    model=module.fit(train.copy())
    values=[]
    for h,f in pairs:
        pred=np.asarray(module.predict(model,h.copy(),f.copy()),float)
        if pred.shape!=(N,): raise ValueError('wrong output shape')
        values.append(pred/f.capacity_mw.to_numpy())
    return np.stack(values)

def diagnostic():
    """Unattainable oracle checks on development blocks. Never returned as models."""
    df=load_data()
    rows=[]
    for cut in DEV:
        train=prefix(df,cut)
        co=physics_fit(train)
        full,x,z=inputs_for(df,cut,'dev')
        for name,g,t in [('given_actual_weather',z.g,z.t),('given_actual_ghi',z.g,x.ft),
                         ('given_actual_temp',x.f,z.t),('forecast_only',x.f,x.ft)]:
            loss=score(convert(co,x.s,g,t),z.y)
            for ((c,s,date),*_),nmae in zip(full,loss):
                rows.append(dict(cut=c,site=s,date=date,scenario=name,nmae=nmae))
    t=save(rows,'diagnostic_dev.csv')
    print(t.groupby('scenario').nmae.mean())

if __name__=='__main__':
    diagnostic()
