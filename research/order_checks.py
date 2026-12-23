"""Independent state-count sensitivity to information carried by NWP and temperature."""
from common import *
from states import observe,fit_regimes,hold
from sklearn.metrics import adjusted_rand_score
import sky

def main():
    f,ft,g,t,y=arrays(load_data())
    w=sky.recover(f,ft)
    # Fixed rounded bounds supported by the first 77 days; deterministic, per-day transform.
    latent=sky.weather_features(w)
    obs=observe(g,'seasonal')
    measured=np.column_stack((obs,np.log(np.diff(t,n=2,axis=1).std(1))))
    rows=[]
    consensus=[]
    ref=pd.read_csv(OUT/'inferred_development.csv').state.values
    agree={'relative':ref}
    for key,features in [('cloud',latent),('measured_temp',measured)]:
        allx=features.reshape(3,205,-1)
        for cut in (*DEV,205):
            x=allx[:,:cut].reshape(-1,features.shape[-1])
            for k in range(1,7):
                for memory in (False,True):
                    m=fit_regimes(x,[cut]*3,k,memory)
                    r=dict(view=key,cut=cut,k=k,model='HMM' if memory else 'GMM',bic=m.bic,
                           init_ari=m.init_ari,min_share=m.low_mass,converged=m.converged,seed=m.seed)
                    if cut<205:
                        r['log_score']=hold(m,allx,cut).mean()
                    elif memory and k==3:
                        lab=m.labels(x,[cut]*3)
                        agree[key]=lab
                        for j in range(3):
                            v=x[lab==j]
                            consensus.append(dict(view=key,state=j,count=len(v),mean_1=v[:,0].mean(),
                                        mean_2=np.exp(v[:,1]).mean(),sd_2=np.exp(v[:,1]).std(),
                                        p_low=m.transition[j,0],p_mix=m.transition[j,1],p_high=m.transition[j,2]))
                    rows.append(r)
        print(key,flush=True)
    r=save(rows,'order_extra.csv')
    save(consensus,'independent_states.csv')
    save([dict(view=a,other=b,ari=adjusted_rand_score(v,u),same=(v==u).mean()) for a,v in agree.items()
          for b,u in agree.items() if a<b],'independent_agreement.csv')
    print(r.groupby(['view','model','k']).log_score.mean().unstack().round(4).to_string())
    print(r[r.cut==205].pivot(index=['view','model'],columns='k',values='bic').round(1).to_string())

if __name__=='__main__':main()
