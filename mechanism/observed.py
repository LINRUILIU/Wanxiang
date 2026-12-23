"""Retrospective check of reference labels. No new power predictions here."""
from process import *
from sklearn.mixture import GaussianMixture

def parameters(field):
    supp=read('support')
    par=supp.loc[(supp.field==field)&(supp.period=='fit'),['low','high','season']].iloc[0].values
    fit=read('process_parameters')
    theta=fit.loc[(fit.field==field)&(fit.period=='fit')].sort_values('state')[['mu','day_sd','ar_sd','phi']].values
    return par.astype(float),theta

def transformed(w,g):
    fields=get_fields(w,g)
    out={}
    for key in fields:
        par,theta=parameters(key)
        z,jac,bad=inverse(*fields[key],par)
        assert not bad.any()
        out[key]=(z,fields[key][1],theta)
    return out

def geometry_from_prefix(w,day,site,fit):
    # Reconstruct deterministic geometry without any daily NWP fields after day 205.
    omega=day*2*np.pi/365
    H=np.column_stack([np.ones(len(day)),np.sin(omega),np.cos(omega)])
    length=H@np.linalg.lstsq(H[fit],w['length'][fit],rcond=None)[0]
    noon=np.array([np.median(w['noon'][fit&(site==s)]) for s in 'ABC'])[np.searchsorted(list('ABC'),site)]
    u=(np.arange(96)-noon[:,None])/length[:,None]+.5
    env=np.sin(np.pi*np.clip(u,0,1))**1.18
    return dict(env=env,length=length)

def classify(z,h,theta):
    s=sufficient(z,h)
    scores=np.stack([-nll(s,row) for row in theta],axis=-1)
    return scores.argmax(1),np.diff(np.sort(scores,axis=1),axis=1)[:,-1]

def gmm_check(z,h,fit,tab):
    level=weighted_mean(z,h)
    rms=np.sqrt(weighted_mean(np.diff(z,axis=1)**2,h[:,1:]&h[:,:-1]))
    table=[]
    for key,X in [('scale',np.log(rms)[:,None]),('level_scale',np.column_stack([level,np.log(rms)]))]:
        for size in range(1,6):
            model=GaussianMixture(size,n_init=12,random_state=SEED).fit(X[fit])
            assert model.converged_
            table.append(dict(view=key,n_components=size,bic=model.bic(X[fit]),
                    fit_log_density=model.score(X[fit]),later_log_density=model.score(X[~fit])))
            if size==3:
                order=np.argsort(model.means_[:,-1])
                labels=np.array([2,0,1])[order.argsort()][model.predict(X)]
                tab['gmm_'+key]=labels
    save(table,'mixture_order')
    return level,rms

def markov(k,day,site):
    # Only statistics of retrospective state sequences, not forecasts of power.
    m1=np.roll(k,1);m2=np.roll(k,2)
    out=[]
    for period,ix in [('fit',(day<=FIT)&(day>1)),('later',day>FIT)]:
        for s in ['all','A','B','C']:
            a=ix if s=='all' else ix&(site==s)
            for j in range(3):
                m=a&(m1==j)
                c=np.bincount(k[m],minlength=3)
                for name,q in [('all_days',m),('entered',m&(day>2)&(m1!=m2)),('continued',m&(day>2)&(m1==m2))]:
                    count=np.bincount(k[q],minlength=3)
                    pi=count/max(1,q.sum())
                    out.append(dict(period=period,site=s,yesterday=j,run=name,n=q.sum(),
                        low=pi[0],mixed=pi[1],high=pi[2],stay=pi[j],switches=q.sum()-count[j]))
    save(out,'retrospective_transitions')

def main():
    d,f,ft,g,t,y,w,lab,day,post,k=data()
    fit=day<=FIT
    site=sites(d)
    alt=geometry_from_prefix(w,day,site,fit)
    field=measured_field(alt,g)
    par,theta=parameters('actual')
    a,_,bad=inverse(*field,par)
    assert not bad.any()
    h=field[1]
    label,gap=classify(a,h,theta)
    z2,h2,_=transformed(w,g)['actual']
    check,_=classify(z2,h2,theta)
    assert np.array_equal(check,label)
    tab=lab[['site','date']].assign(period=np.where(fit,'fit','later'),observed205=k,
                 observed205_p=post.max(1),process_ref=label,log_gap=gap,
                 max_env_diff=abs(alt['env']-w['env']).max(1))
    level,rms=gmm_check(a,h,fit,tab)
    tab=tab.assign(actual_level=level,actual_rms=rms)
    for edge in (.1,.25):
        v,_=classify(a,alt['env']>edge,theta)
        tab['edge'+str(round(edge*100))]=v
    save(tab,'observed_states')
    markov(label,day,site)
    e=read('evidence_days')
    cases=e.merge(tab,on=['date','site'],how='left',validate='1:1')
    assert cases.process_ref.notna().all()
    cols=KEYS+['phase','pred','ref','ref_p','confidence','process_ref','log_gap',
        'gmm_scale','gmm_level_scale','edge10','edge25','actual_level','actual_rms','sd_z',
        'history_changed','Main','NoHistory','MixtureMedian']
    save(cases.loc[(cases.pred!=cases.ref)|(cases.pred!=cases.process_ref)|(cases.ref!=cases.process_ref),cols],
         'label_audit')
    print('Geometry difference, max',tab.max_env_diff.max())
    for col in ['observed205','gmm_scale','gmm_level_scale','edge10','edge25']:
        print(col,'disagreements with process reference',
              [(tab.loc[ix,col]!=label[ix]).sum() for ix in [fit,~fit]],(cases[col]!=cases.process_ref).sum())
    print(pd.crosstab(cases.process_ref,cases.pred))
    print(read('mixture_order').round(4).to_string(index=False))

if __name__=='__main__':main()
