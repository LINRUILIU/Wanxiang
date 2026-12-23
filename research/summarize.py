"""Compact tables of paired scores. Negative point differences favor the named method."""
from common import *
from review import check,METHODS
TAGS=('traditional','augment','state_tree','analog','neural','sky_tree','mixture','coupled',
      'refine','neural_cloud','finalists')
KEYS=['cut','site','date']
PHASES=['dev','extra','default','reserve']

def paired_ci(b,method,base,phase):
    a=b[method]-b[base]
    # Fixed blocks shared across methods. Never resample the stations separately.
    day=a.groupby(level=['cut','date']).mean()
    rng=np.random.default_rng(SEED)
    reps=10000
    if phase=='dev':
        folds=[]
        for c in DEV:
            v=day.loc[c].to_numpy()
            size=(len(v)+6)//7
            i=rng.integers(0,len(v),size=(reps,size))
            ind=(i[:,:,None]+np.arange(7))%len(v)
            folds.append(v[ind.reshape(reps,-1)[:,:len(v)]].mean(axis=1))
        values=np.mean(folds,0)
    else:
        v=day.to_numpy() if phase=='default' else day.groupby(level='cut').mean().to_numpy()
        values=v[rng.integers(0,len(v),size=(reps,len(v)))].mean(1)
    return np.percentile(values,[2.5,97.5])

def wide(t):
    assert (t.groupby(['method','site']).size().nunique()==1)
    w=t.pivot(index=KEYS,columns='method',values='nmae')
    assert w.notna().all().all()
    return w

def stat(w,phase,method,base='v1'):
    a=w[method]-w[base]
    lo,hi=paired_ci(w,method,base,phase)
    worst=a.idxmax()
    return dict(phase=phase,method=method,base=base,n=len(w),dates=len(w.index.unique('date')),
           nmae=w[method].groupby(level='site').mean().mean(),
           reference=w[base].mean(),delta_pp=a.mean(),improvement_pct=-100*a.mean()/w[base].mean(),
           ci_low=lo,ci_high=hi,wins=(a < -1e-9).sum(),ties=(abs(a)<=1e-9).sum(),
           losses=(a>1e-9).sum(),date_wins=(a.groupby(level='date').mean() < -1e-9).sum(),
           improved_folds=(a.groupby(level='cut').mean() < -1e-9).sum(),worst_delta=a.max(),
           worst_site=worst[1],worst_date=worst[2],median_delta=a.median())

def tables():
    check()
    dev=pd.concat([pd.read_csv(OUT/(tag+'_dev.csv')).assign(family=tag) for tag in TAGS],ignore_index=True)
    perf=pd.concat([pd.read_csv(OUT/(tag+'_dev_time.csv')).assign(family=tag) for tag in TAGS],ignore_index=True)
    assert not dev.duplicated([*KEYS,'method']).any()
    devw=wide(dev)
    assert len(devw)==300
    summary=[]
    for method,s in devw.items():
        delta=s-devw.v1
        g=s.groupby(level='cut').mean()
        summary.append(dict(method=method,family=dev.loc[dev.method==method,'family'].iloc[0],mean=s.mean(),
              delta_v1=delta.mean(),wins=(delta<-1.e-9).sum(),worst_delta=delta.max(),
              win_folds=(delta.groupby(level='cut').mean()<-1.e-9).sum(),
              **{f'd{j}':z for j,z in g.items()},**s.groupby(level='site').mean().to_dict(),
              stage_time=perf.loc[perf.method==method,'seconds'].sum()))
    save(pd.DataFrame(summary).sort_values(['mean','method']),'development_methods.csv')
    save(devw.reset_index(),'development_cases.csv')
    t=pd.concat([pd.read_csv(OUT/f'review_{s}.csv') for s in ['v1','reserve']])
    data={'dev':devw,**{k:wide(s) for k,s in t.groupby('phase')}}
    assert [len(data[k]) for k in PHASES]==[300,48,12,45]
    assert len(set().union(*[set(b.index) for b in data.values()]))==405
    totals=[];detail=[];splits=[];pairs=[];comparisons=[];groups=[];allblocks=[]
    for phase in PHASES:
        b=data[phase]
        assert set(METHODS).issubset(b.columns)
        totals.append(stat(b,phase,'Main'))
        for method in METHODS:
            comparisons.append(stat(b,phase,method))
        for method,base in [('Main','NoVolatility'),('Main','NoHistory'),('Main','YesterdayState'),
                ('Main','Main_K4'),('Main','MixtureMedian'),('Main','NoWithinDay'),('Main','NoDailyLevel'),
                ('LGB1_cloud_sd','LightGBM_h1'),('CloudTree_markov_mix','LGB1_cloud_sd')]:
            pairs.append(stat(b,phase,method,base))
        for site,s in b.groupby(level='site'):
            detail.append(dict(site=site,phase=phase,n=len(s),v1=s.v1.mean(),v2=s.Main.mean(),
                      delta_pp=(s.Main-s.v1).mean(),wins=(s.Main<s.v1).sum(),ridge=s.OriginalRidge.mean()))
        for cut,s in b.groupby(level='cut'):
            splits.append(dict(phase=phase,cut=cut,n=len(s),v1=s.v1.mean(),v2=s.Main.mean(),
                               delta_pp=(s.Main-s.v1).mean(),wins=(s.Main<s.v1).sum()))
        file='forecast_diagnostic_dev.csv' if phase=='dev' else ('diagnostic_reserve.csv'
               if phase=='reserve' else 'diagnostic_v1.csv')
        diagnostic=pd.read_csv(OUT/file).set_index(KEYS)
        pp=b[METHODS].join(diagnostic[['ref','pred','confidence','correct','increment_std']])
        assert not pp.isna().any().any()
        pp=pp.assign(phase=phase,delta_pp=pp.Main-pp.v1).reset_index()
        for state,s in pp.groupby('ref'):
            groups.append(dict(phase=phase,state=state,n=len(s),v1=s.v1.mean(),v2=s.Main.mean(),
                               delta_pp=s.delta_pp.mean(),state_agreement=s.correct.mean()))
        allblocks.append(pp)
    print(save(totals,'primary.csv').round(5).to_string(index=False))
    print(save(detail,'sites.csv').round(4).to_string(index=False))
    print(save(groups,'by_state.csv').round(4).to_string(index=False))
    save(splits,'by_cut.csv')
    save(comparisons,'comparison.csv')
    save(pairs,'paired_ablation.csv')
    out=pd.concat(allblocks,ignore_index=True)
    save(out,'paired_cases.csv')
    save(out.sort_values('delta_pp',ascending=False).groupby('phase').head(3),'worst_cases.csv')
    t=pd.DataFrame(comparisons)
    mat=t.pivot(index='method',columns='phase',values='nmae')[PHASES].loc[METHODS]
    save(mat.reset_index(),'scoreboard.csv')
    print(mat.round(5).to_string())
    return out

if __name__=='__main__':tables()
