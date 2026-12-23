"""Fixed information probes on the gate only. Never refit the v2 power curves."""
from panel import *
from process import nll,sufficient,fit_given
from paired import summarize_gain

def regime_temperature(sites_,length,ft,x):
    background=(ft-v2.TEMP_CYCLE-x).mean(1)
    X=np.column_stack(((length-48)/8.4,sites_=='B',sites_=='C'))
    return background,X

def temp_evidence(train_signal,train_length,ft,site,prob,p):
    bg,X=regime_temperature(site,train_length,ft,train_signal)
    bg2,X2=regime_temperature(p.x.s,p.length,p.x.ft,p.proxy)
    def matrix(u):
        return np.concatenate([np.broadcast_to(u[:,None,:],(len(u),3,3)),
                  np.broadcast_to(np.eye(3),(len(u),3,3))],axis=2)
    m=matrix(X).reshape(-1,6)
    r=prob.ravel()
    mu=np.linalg.solve(m.T@(m*r[:,None]),m.T@(np.repeat(bg,3)*r))
    resid=bg[:,None]-matrix(X)@mu
    var=(resid**2*prob).sum()/len(X)
    pred=bg2[:,None]-matrix(X2)@mu
    return -.5*pred**2/var,bg2-X2@mu[:3],mu,np.sqrt(var)

def probe(train,p):
    f,ft,*_=arrays(train)
    S=sites(train)
    prob=state_train(p.model,train)
    signal,en,L,_=v2._cloud(f,ft)
    z=v2._logit(signal,*p.model[1][1])
    theta=fit_given(z,np.ones_like(f,bool),prob.argmax(1))
    t=sufficient(p.z,np.ones_like(p.z,bool))
    l=np.stack([-nll(t,u) for u in theta],axis=1)
    tmp,background,mu,sd=temp_evidence(signal,L,ft,S,prob,p)
    A=p.model[1][0][-2]
    r=prob.reshape(3,-1,3)
    counts=np.einsum('sni,snj->sij',r[:,:-1],r[:,1:])
    siteA=norm(counts+12*A)
    ids=np.searchsorted(['A','B','C'],p.x.s)
    station=np.einsum('ni,nij->nj',p.p_last,siteA[ids])
    counts2=np.einsum('sni,snj,snk->ijk',r[:,:-2],r[:,1:-1],r[:,2:])
    two=norm(counts2+12*A)
    hist=state_emission(p.model,p.x.hg,p.x.ht)
    prev2=v2._filter(hist,A,p.model[1][0][-1])[:,-2]
    lag2=np.einsum('ni,nj,ijk->nk',prev2,p.p_last,two)
    out=dict(frozen=p.q,add_temp=posterior(p.ll+tmp,p.prior),
        site_prior=posterior(p.ll,station),lag_two=posterior(p.ll,lag2),
        full_density=posterior(l,p.prior),no_hist=posterior(p.ll,p.mass))
    return out,dict(temp_sd=sd,bg_low=mu[3],bg_mixed=mu[4],bg_high=mu[5],
         high_minus_low=mu[5]-mu[3],season=mu[0],site_B=mu[1],site_C=mu[2]),background,tmp

def summarize(t):
    stats=[]
    for key,u in t.groupby('probe',sort=False):
        for group,ix in [('all',np.ones(len(u),bool)),('dev',u.phase=='dev'),('later',u.phase!='dev')]:
            v=u[ix]
            stats.append(dict(probe=key,group=group,n=len(v),mae=v.mae.mean(),gain=v.gain.mean(),
                changes=v.changed.sum(),helped=(v.gain>.000001).sum(),hurt=(v.gain<-.000001).sum(),
                alt_errors=v.alt_error.sum(),old_errors=v.old_error.sum(),
                brier=v.brier.mean(),old_brier=v.old_brier.mean(),logloss=v.logloss.mean(),
                old_logloss=v.old_logloss.mean(),expected_errors=(1-v.confidence).sum()))
    return save(stats,'gate_summary')

def main():
    events=[]
    co=[]
    audit=read('observed_states')[['site','date','process_ref']]
    for cut,train,p,y,t in folds():
        prob,line,bg,lik=probe(train,p)
        co.append(dict(cut=cut,**line))
        data=t[KEYS+['phase','pred','ref','Main']].merge(audit,on=['site','date'],how='left',validate='1:1')
        np.testing.assert_array_equal(data.date,t.date)
        ref=data.process_ref.values
        old=data.ref.values
        loss3=loss(p.powers,y.y[:,None,:])
        for key,q in prob.items():
            pick=q.argmax(1)
            e=rows(loss3,pick)
            a=data.assign(probe=key,choice=pick,changed=pick!=p.pick,confidence=q.max(1),
                old_error=pick!=old,alt_error=pick!=ref,
                logloss=-np.log(np.maximum(1e-15,rows(q,ref))),
                old_logloss=-np.log(np.maximum(1e-15,rows(q,old))),
                brier=((q-np.eye(3)[ref])**2).sum(1),old_brier=((q-np.eye(3)[old])**2).sum(1),
                mae=e,gain=data.Main-e,temp_base=bg,temp_high_vs_low=lik[:,2]-lik[:,0])
            for j in range(3):a['p_'+str(j)]=q[:,j]
            events.append(a)
    save(pd.DataFrame(co).drop_duplicates(),'gate_thermal')
    result=save(pd.concat(events,ignore_index=True),'gate_days')
    tab=summarize(result)
    save(result[result.changed],'gate_changes')
    gain=result.pivot(index=KEYS,columns='probe',values='gain').reset_index()
    keys=['add_temp','site_prior','lag_two','full_density','no_hist']
    u=summarize_gain(gain,keys,'gate')
    print(tab[['probe','group','mae','gain','changes','helped','hurt','alt_errors','old_errors','brier','logloss','old_logloss']].round(5).to_string(index=False))
    print(u[u.group=='all'][['probe','gain','lower','upper','worst','best']].round(4).to_string(index=False))

if __name__=='__main__':main()
