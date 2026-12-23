"""Open public observations only after the full set of simulated medians has been saved."""
from fit import (np,pd,KEYS,pv,ASSESSED,STUDENT,CUTS,DEV,CHECK,FOLDER,NAMES,FAMILIES,N,
                 frozen_inputs,read_json,digest)
from conditional_risk import REPS,SOURCES
from scoring import draws


def score():
    sims=pv.load('simulations',FOLDER)
    med=np.load(FOLDER/'medians.npy',allow_pickle=False)
    assert len(sims)==len(med)==675*len(FAMILIES)*len(SOURCES)
    assert np.all(np.isfinite(med)&(med>=0)&(med<=1))
    with np.load(ASSESSED/'forecasts.npz',allow_pickle=False) as a:
        base=a['v2']
        keys=pd.DataFrame(a['keys'],columns=KEYS)
        keys['cut']=keys.cut.astype(int)
        pick=a['chosen']
    assert keys.groupby('site').size().eq(225).all()
    raw=pd.read_csv(STUDENT/'train.csv',parse_dates=['time']).sort_values(['site','time'])
    raw['date']=raw.time.dt.strftime('%Y-%m-%d')
    assert raw.groupby(['site','date']).size().eq(N).all()
    index=pd.MultiIndex.from_frame(raw.iloc[::N][['site','date']])
    ix=index.get_indexer(pd.MultiIndex.from_frame(keys[['site','date']]))
    assert ix.min()>=0
    y=(raw.power_mw/raw.capacity_mw).to_numpy().reshape(-1,N)[ix]
    loss=lambda a,b:100*np.abs(a-b).mean(1)
    ref=pd.read_csv(ASSESSED/'days.csv')
    ref=keys.merge(ref,on=KEYS,validate='1:1',how='left')
    np.testing.assert_allclose(loss(base,y),ref.v2,rtol=0,atol=1e-8)
    assert np.all(ref.weather==np.array(NAMES)[pick])
    W=draws(ref)
    by_day=[];scores=[]
    for (source,name),s in sims.groupby(['source','model']):
        f=s.copy()
        lookup=pd.MultiIndex.from_frame(f[KEYS])
        idx=lookup.get_indexer(pd.MultiIndex.from_frame(keys))
        assert len(f)==675 and idx.min()>=0 and not lookup.duplicated().any()
        f=f.iloc[idx]
        pred=med[f.index]
        f=f.reset_index(drop=True)
        assert f.weather.eq(ref.weather).all() and f.offset.eq(ref.offset).all()
        np.testing.assert_allclose(f[['q_rain','q_cloud','q_clear']].sum(1),1.,rtol=0,atol=1.e-9)
        f['actual_v2']=ref.v2
        f['actual_median']=loss(pred,y)
        f['actual_gain']=f.actual_v2-f.actual_median
        f['miss']=ref.reference.ne(ref.weather)*1.
        f['predicted_improvement_lo']=f.sim_v2-f.independent
        f['predicted_improvement_hi']=f.sim_v2-f.train_opt
        by_day.append(f)
        groups=[('all',f),('early',f[f.cut.isin(DEV)]),('late',f[f.cut.isin(CHECK)]),
                ('nonoverlap',f[f.offset.isin([7,15,23,31])]),('local12',f[(f.cut==333)&f.offset.isin([7,15,23,31])])]
        for j,sel in groups[:3]:
            groups.extend((j+'_'+key,g) for key,g in sel.groupby('weather'))
        groups.extend(('cut_'+str(k),g) for k,g in f.groupby('cut'))
        for label,t in groups:
            fields=['sim_v2','train_opt','independent','oracle_train','oracle_independent',
                    'actual_v2','actual_median','actual_gain','predicted_improvement_lo','predicted_improvement_hi']
            summary=dict(group=label,source=source,model=name,n=len(t),dates=t.date.nunique(),
                         expected_misses=t.expected_miss.sum(),observed_misses=int(t.miss.sum()),
                         **t[fields].mean().to_dict())
            summary['sim_v2_se']=np.sqrt(t.sim_var.sum()/REPS)/len(t)
            summary['mc_paired_se_proxy']=np.sqrt(t.paired_mc_var.sum())/len(t)
            gains=t.groupby('cut').actual_gain.mean()
            summary['positive_cuts']=int((gains>0).sum())
            summary['n_cuts']=len(gains)
            best=t.groupby('date').actual_gain.sum().idxmax()
            summary['without_best_date']=t.loc[t.date!=best,'actual_gain'].mean()
            if len(gains)>1:
                summary['without_any_cut_min']=min(t.loc[t.cut!=k,'actual_gain'].mean() for k in gains.index)
            u=W[:,t.index]
            good=u.sum(1)>0
            for col in ('actual_gain','actual_v2'):
                value=(u[good]@t[col].values)/u[good].sum(1)
                summary[col+'_lo'],summary[col+'_hi']=np.quantile(value,[.025,.975])
            scores.append(summary)
    pv.save(pd.concat(by_day,ignore_index=True),'paired_days',FOLDER)
    tab=pv.save(scores,'summary',FOLDER)
    assert frozen_inputs()==read_json(FOLDER/'sources.json')
    assert abs(tab.query('group=="local12"').actual_v2.mean()-1.2357)<.00006
    assert abs(tab.query('group=="all"').actual_v2.mean()-2.19805736714)<1e-9
    assert abs(tab.query('group=="all_多云"').actual_v2.mean()-3.72859573632)<1e-9
    info=dict(reps=REPS,stations=3,cuts=list(CUTS),dates=225,station_days=675,
              points=675*N,scenarios=len(FAMILIES)*len(SOURCES),
              outputs={p.name:digest(p) for p in sorted(FOLDER.iterdir()) if p.name!='checks.json'})
    pv.dump(info,FOLDER/'checks.json')
    print(tab[tab.group.isin(['all','all_多云'])][['group','source','model','n','expected_misses',
        'actual_v2','sim_v2','oracle_train','train_opt','independent','predicted_improvement_lo',
        'actual_median','actual_gain','actual_gain_lo','actual_gain_hi']].round(5).to_string(index=False))


if __name__=='__main__':score()
