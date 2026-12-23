"""Small structural contrasts on the four development cutoffs only."""
from protocol import *
import response as rsp
from panel import pow_ratio

def training(train,p):
    f,ft,g,t,_=arrays(train)
    prob=panel.state_train(p.model,train)
    signal,env,length,_=v2._cloud(f,ft)
    z=v2._logit(signal,*p.model[1][1])
    fit=rsp.fit_response(g,env,length,z,prob)
    th=rsp.fit_temperature(g,t,ft,signal,env,length,prob,v2.TEMP_CYCLE)
    return prob,signal,env,length,z,fit,th

def estimate(train,p):
    prob,signal,env,length,z,fit,th=training(train,p)
    result={'v2':(p.ghat,p.x.ft)}
    t2=rsp.temperature(th,p.ghat,p.env,p.length,p.x.ft,p.proxy,v2.TEMP_CYCLE,p.pick)
    result['thermal']=(p.ghat,t2)
    meta=[]
    for name,ar,pooled in [('separate',False,False),('share',False,True),('latent',True,True)]:
        params=rsp.estimate(z,prob,fit,ar=ar,pooled=pooled)
        g=rsp.curve(params,p.z,p.env,p.length,p.pick)
        result[name]=(g,p.x.ft)
        for j,(a,b,c) in enumerate(params[2]):
            meta.append(dict(name=name,state=NAMES[j],floor=params[0][0],ceiling=params[0][1],
                rho_actual=fit[3],rho_forecast=fit[4],intercept=a,day=b,within=c,
                temp_sensitivity=th[0],temp_forecast=th[1][-1]))
    result['joint']=(g,rsp.temperature(th,g,p.env,p.length,p.x.ft,p.proxy,v2.TEMP_CYCLE,p.pick))
    return result,meta

def score(frame,p,y,paths):
    table=frame.copy()
    table['weather']=np.array(NAMES)[p.pick]
    table['confidence']=p.q.max(1)
    table['sun']=p.B.mean(1)/1000
    for key,(g,t) in paths.items():
        assert g.shape==t.shape==y.y.shape and np.isfinite(g+t).all()
        out=pow_ratio(p.coeff,g,t)
        table[key]=loss(out,y.y)
        table['bias_'+key]=100*(out-y.y).mean(1)
        table['ghi_'+key]=abs(g-y.g).mean(1)
        table['tmp_'+key]=panel.weighted_mean(abs(t-y.t),p.env)
        table['shift_'+key]=loss(out,p.pred)
    return table

def known_disagreements(t):
    old=pd.read_csv(FIX/'results/budget_days.csv')
    days=old.loc[old.pred!=old.process_ref,'date']
    return t.date.isin(days)

def top(x,q=.05):
    return np.sort(x)[-int(np.ceil(len(x)*q)):].mean()

def overview(t,methods,tag):
    verify_v2(t)
    clean=~known_disagreements(t)
    res=[]
    for group,part in [('all',t),('omit_known_dates',t[clean]),*t.groupby('weather'),*t.groupby('cut'),*t.groupby('site')]:
        for key in methods:
            a=part.v2.to_numpy();v=part[key].to_numpy()
            delta=a-v
            by_date=part.assign(diff=delta).groupby('date')['diff'].mean()
            res.append(dict(group=group,method=key,n=len(part),mean=v.mean(),gain=delta.mean(),median_gain=np.median(delta),
                wins=(delta>1e-8).sum(),losses=(delta< -1e-8).sum(),
                drop_best=(delta.sum()-delta.max())/(len(delta)-1),
                drop_date=(by_date.sum()-by_date.max())/(len(by_date)-1),
                es95=top(v),es95_gain=top(a)-top(v),worst=v.max(),min_gain=delta.min(),
                abs_bias=part['bias_'+key].abs().mean(),ghi=part['ghi_'+key].mean(),
                thermal=part['tmp_'+key].mean(),shift=part['shift_'+key].mean()))
    u=save(res,tag+'_summary')
    print(u.pivot(index='method',columns='group',values='gain').round(5).to_string())
    print(u[u.group=='all'][['method','mean','gain','wins','drop_best','drop_date','es95','es95_gain','worst','abs_bias','ghi','thermal','shift']].round(5).to_string(index=False))
    return u

def main():
    tables=[];stats=[]
    for cut,train,pairs,actual,t in prepare('dev'):
        p=frozen(train,pairs)
        paths,meta=estimate(train,p)
        stats.extend([dict(cut=cut,**v) for v in meta])
        tables.append(score(t,p,targets(actual),paths))
    save(stats,'dev_coefficients')
    u=save(pd.concat(tables,ignore_index=True),'dev_days')
    overview(u,list(paths),'dev')

if __name__=='__main__':main()
