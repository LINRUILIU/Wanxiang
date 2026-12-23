"""Evaluate the constrained daily + within-day model, with fixed risk contrasts."""
from protocol import *
from development import rsp,score,training,overview

def params(train,p):
    prob,signal,env,length,z,fit,th=training(train,p)
    fit,reverse=rsp.share_increment(z,prob,fit)
    m=rsp.estimate(z,prob,fit,ar=True,pooled=True)
    sigma=rsp.spread(m,z,fit,prob)
    return m,sigma,th,reverse

def contrasts(model,ghat,z,q,env,length,ft,signal,full=True):
    m,sigma,th,_=model
    k=q.argmax(-1)
    def temp(ghi):return rsp.temperature(th,ghi,env,length,ft,signal,v2.TEMP_CYCLE,k)
    def thermal(ghi):return ghi,temp(ghi)
    latent=rsp.curve(m,z,env,length,k)
    linear=rsp.displacement(m,sigma,z,env,length,q)
    avg=.5*(ghat+latent)
    both=temp(avg)
    result={'v2':(ghat,ft),'moment':(latent,ft),'adjusted':thermal(latent),
        'avg':(avg,ft),'shared_temp':thermal(avg),'first_order':thermal(avg+linear),
        'risk_only':(ghat+linear,ft)}
    if full:
        med=rsp.displacement(m,sigma,z,env,length,q,kind='median')
        result['mixture']=thermal(avg+med)
    return result

def main():
    tables=[];coef=[]
    for cut,train,pairs,obs,t in prepare('dev'):
        p=frozen(train,pairs)
        model=params(train,p)
        m,sigma,th,reverse=model
        for j in range(3):
            coef.append(dict(cut=cut,weather=NAMES[j],reverse=reverse,day=m[2][j,1],
                       within=m[2][j,2],intercept=m[2][j,0],sigma=sigma[j]))
        paths=contrasts(model,p.ghat,p.z,p.q,p.env,p.length,p.x.ft,p.proxy)
        tables.append(score(t,p,targets(obs),paths))
    save(coef,'moment_params')
    t=save(pd.concat(tables,ignore_index=True),'moment_days')
    overview(t,list(paths),'moment')

if __name__=='__main__':main()
