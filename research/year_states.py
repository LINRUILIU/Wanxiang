"""Post-freeze, full-year descriptive estimates. Never imported into a predictor."""
from common import *
from review import check
from states import fit_regimes,observe,runs,normalise
from sklearn.metrics import adjusted_rand_score
from simulate import markov_counts
import sky,mixture,analog

def main():
    check()
    d=load_data(365)
    f,ft,g,t,y=arrays(d)
    s=sites(d)
    w=sky.recover(f,ft)
    day=d.time.dt.dayofyear.values[::N]
    hour=2*np.pi*day/365
    X=np.stack([np.ones(len(d)//96),np.cos(hour),np.sin(hour)],axis=1)
    a=np.linalg.lstsq(X,w['length'],rcond=None)[0]
    yearly=dict(exponent=sky.EXP,length_center=a[0],length_amp=np.hypot(*a[1:]),
             length_phase=np.arctan2(-a[1],a[2])*365/(2*np.pi),
             length_maxerr=abs(w['length']-X@a).max(),rmse_max=w['rmse'].max(),rmse_mean=w['rmse'].mean())
    print(yearly)
    save([yearly],'year_geometry.csv')
    model=mixture.fit_variant(d,labels='both',robust=True)
    F=sky.weather_features(w,model['bounds'])
    G=np.column_stack((observe(g,'seasonal'),np.log(np.diff(t,2,axis=1).std(1))))
    views={'cloud':F,'measured_temp':G}
    labels,selection={},[]
    for key,z in views.items():
        for k in range(1,7):
            m=fit_regimes(z,[365]*3,k)
            selection.append(dict(view=key,k=k,bic=m.bic,init_ari=m.init_ari,
                       min_share=m.low_mass,converged=m.converged))
            if k==3:
                labels[key]=m.labels(z,[365]*3)
            if k==4 and key=='measured_temp':
                labels['four']=m.labels(z,[365]*3)
    print(save(selection,'year_order.csv').round(3).to_string(index=False))
    L=labels['measured_temp']
    P=labels['cloud']
    own=model['state']['prob'].argmax(1)
    print('agreement',np.mean(L==P),'ARI',adjusted_rand_score(L,P))
    tab=pd.DataFrame(dict(site=s,date=d.time.iloc[::96].dt.date.values,measured_state=L,
             nwp_state=P,candidate_training_state=own,mean_nwp_latent=F[:,0],nwp_increment_sd=np.exp(F[:,1]),
             nwp_rmse=w['rmse'],noon=w['noon'],length=w['length'],ghi_level=G[:,0],
             roughness=np.exp(G[:,1]),temp_variability=np.exp(G[:,2]),power_mean=y.mean(1)))
    save(tab,'year_labels.csv')
    save(tab.assign(day=day,four=labels['four'])[['date','site','day','measured_state','four','length',
         'nwp_increment_sd','ghi_level','roughness','temp_variability']],"year_four.csv")
    trans=[];evidence=[]
    for site in ['pooled',*np.unique(s)]:
        ix=np.ones(len(s),bool) if site=='pooled' else s==site
        target=tab[ix]
        z=L[ix]
        counts=sum(markov_counts(t.measured_state.values) for _,t in target.groupby('site'))
        dwell=sum([runs(t.measured_state.values) for _,t in target.groupby('site')],[])
        evidence.append(dict(site=site,n=len(z),agree=(z==P[ix]).sum(),ari=adjusted_rand_score(z,P[ix]),
                agree_candidate=(z==own[ix]).sum(),noon=target.noon.mean() if site!='pooled' else None))
        for k in range(3):
            r=target[target.measured_state==k]
            delays=[v for state,v in dwell if state==k]
            trans.append(dict(site=site,state=k,days=len(r),fraction=len(r)/len(target),
                    low=normalise(counts)[k,0],mixed=normalise(counts)[k,1],high=normalise(counts)[k,2],
                    self_rate=normalise(counts)[k,k],run_days=np.mean(delays),longest=max(delays),
                    nwp_increment_sd=r.nwp_increment_sd.mean(),ghi_level=r.ghi_level.mean(),
                    roughness=r.roughness.mean(),temp_variability=r.temp_variability.mean()))
    print(save(trans,'year_transitions.csv').round(3).to_string(index=False))
    save(evidence,'year_agreement.csv')
    save([dict(site=s,a=c[0],b=c[1],c=c[2]) for s,c in model['co'].items()],'power_response.csv')
    print('candidate transition',model['state']['A'].round(3))
    save([dict(state=k,low=A[0],mixed=A[1],high=A[2],
         intercept=b[0]+np.median(q),level_slope=b[1],shape_slope=b[2])
         for k,(A,b,q) in enumerate(zip(model['state']['A'],model['betas'],model['quantiles']))],
         'year_fitted_model.csv')

if __name__=='__main__':main()
