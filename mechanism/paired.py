"""Paired diagnostics. Dates, not 15-minute points, are resampled."""
from panel import *

def circular_weights(n,block,reps,rng):
    r=rng.integers(n,size=(reps,(n+block-1)//block))
    idx=((r[:,:,None]+np.arange(block))%n).reshape(reps,-1)[:,:n]
    w=np.zeros((reps,n),dtype=np.int16)
    np.add.at(w,(np.arange(reps)[:,None],idx),1)
    return w

def make_weights(df,reps=10000):
    rng=np.random.default_rng(SEED)
    assert not df.duplicated(KEYS).any()
    w=np.zeros((reps,len(df)),dtype=np.float32)
    for cut in DEV:
        cols=np.where(df.cut==cut)[0]
        dates,rank=np.unique(df.iloc[cols].date.values,return_inverse=True)
        assert len(dates)==25 and len(cols)==75
        w[:,cols]=circular_weights(25,7,reps,rng)[:,rank]
    cols=np.where(df.cut.isin(CHECK))[0]
    sub=df.iloc[cols]
    assert sub.groupby('cut').size().eq(21).all() and len(cols)==105
    w[:,cols]=circular_weights(len(CHECK),1,reps,rng)[:,np.searchsorted(CHECK,sub.cut.values)]
    assert np.all(w.sum(1)==len(df))
    return w

def summarize_gain(df,cols,path,groups=None):
    df=df.reset_index(drop=True)
    w=make_weights(df)
    base=[('all',np.ones(len(df),bool)),('dev',df.cut.isin(DEV).values),('later',df.cut.isin(CHECK).values)]
    out=[];folds=[]
    if groups is None:groups=[]
    for group,ix in base+groups:
        ix=np.array(ix,dtype=bool)
        u=df.loc[ix]
        z=u[cols].values
        if not len(z):continue
        a=w[:,ix]
        n=a.sum(1)
        b=(a@z)[n>0]/n[n>0,None]
        cuts=np.unique(u.cut)
        loo=[]
        for cut in cuts:
            inside=u.cut.values==cut
            if not inside.all():loo.append(z[~inside].mean(0))
            for j,key in enumerate(cols):
                folds.append(dict(group=group,probe=key,cut=cut,n=inside.sum(),gain=z[inside,j].mean()))
        if not loo:loo=[np.full(len(cols),np.nan)]
        for j,key in enumerate(cols):
            a0=z[:,j]
            left,right=np.quantile(b[:,j],[.025,.975])
            change=np.abs(a0)>1e-7
            fold_gain=[a0[u.cut.values==cut].mean() for cut in cuts]
            out.append(dict(group=group,probe=key,n=len(a0),days=u.date.nunique(),gain=a0.mean(),
               lower=left,upper=right,nblocks=len(cuts),positive_cuts=sum(v>1e-7 for v in fold_gain),
               negative_cuts=sum(v< -1e-7 for v in fold_gain),
               min_leave_cut=np.min(loo,axis=0)[j],max_leave_cut=np.max(loo,axis=0)[j],
               improved=((a0>0)&change).sum(),worse=((a0<0)&change).sum(),worst=a0.min(),best=a0.max(),
               drop_best=(a0.sum()-a0.max())/max(1,len(a0)-1),drop_worst=(a0.sum()-a0.min())/max(1,len(a0)-1)))
    save(folds,path+'_cuts')
    return save(out,path+'_paired')
