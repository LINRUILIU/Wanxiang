"""Numerical and scope checks. This module never regenerates predictions on new dates."""
from panel import *
from process import sufficient,nll
import json
import lock

def pending():
    # Calendar only: use neither measured data nor predictions for these keys.
    known=pd.read_csv(STUDY/'results/paired_cases.csv')
    rows=[]
    for cut in CHECK:
        for offset in range(7,32):
            if offset in (7,11,15,19,23,27,31):continue
            date=pd.Timestamp('2025-01-01')+pd.Timedelta(days=cut+offset)
            for site in 'ABC':
                rows.append(dict(cut=cut,site=site,date=str(date.date()),offset=offset))
    result=pd.DataFrame(rows)
    assert len(result)==270 and result.date.nunique()==90
    assert set(result.date).isdisjoint(known.date)
    return result

def check_likelihood():
    # Independent dense solve for the integrated AR(1) log density.
    rng=np.random.default_rng(SEED)
    mx=0.
    for size in [10,47,96]:
        xy=rng.normal(size=(7,N))
        mask=np.zeros_like(xy,bool)
        lo=(N-size)//2
        mask[:,lo:lo+size]=True
        Y=xy[:,lo:lo+size]
        for par in [[-.4,.7,1.,.84],[.3,1.4,.55,.94],[.8,.50,.35,.68]]:
            mu,sd,ar,phi=par
            v=np.arange(size)
            K=sd**2+ar**2*phi**abs(v[:,None]-v[None,:])
            ref=.5*(size*np.log(2*np.pi)+np.linalg.slogdet(K)[1]+
                       ((Y-mu)*np.linalg.solve(K,(Y-mu).T).T).sum(1))
            score=nll(sufficient(xy,mask),np.array(par))
            mx=max(mx,abs(ref-score).max())
    assert mx<1e-8
    return mx

def check_curves():
    data=json.loads((OUT/'curves.json').read_text(encoding='utf-8'))
    s=pd.concat([pd.read_csv(STUDY/'results'/f'points_{name}.csv')
                for name in ['dev','v1','reserve']],ignore_index=True)
    assert len(data)==405 and len(s)==405*96 and not s.duplicated(['site','time']).any()
    panel=keys(read('evidence_days'))
    maxdelta=0.;maxcost=0.
    for (cut,site,dt),sub in s.groupby(KEYS):
        entry=data[dt[5:]+' '+site]
        assert len(sub)==96
        h=np.array(entry['v'])
        curve=np.zeros((4,96))
        start=entry['s']
        curve[:,start:start+h.shape[1]]=h/10000
        ref=panel.loc[(cut,site,dt)]
        v,nohist=entry['i']
        assert v==ref.pred and nohist==ref.nohist
        np.testing.assert_allclose(np.array(entry['e'])[[v,nohist]],[ref.Main,ref.NoHistory],atol=5.01e-6)
        maxdelta=max(maxdelta,np.max(abs(curve[v]-sub.candidate/sub.capacity)),
                     np.max(abs(curve[3]-sub.observed/sub.capacity)))
        maxcost=max(maxcost,abs(loss(curve[:3],curve[3])-np.array(entry['e'])).max())
    assert maxdelta<5.01e-5 and maxcost<.0062
    return len(s),maxdelta,maxcost

def verify():
    assert __debug__,'Run without -O: assertions are part of this check'
    snapshot=lock.verify()
    orig=keys(pd.read_csv(STUDY/'results/paired_cases.csv'))
    n=len(orig)
    assert n==405 and orig.index.is_unique
    assert keys(read('decision_days')).index.equals(orig.index)
    for name in ['evidence_days','budget_days','bridge_days','residual_days','power_days']:
        t=keys(read(name))
        assert orig.index.equals(t.index)
        col='v2' if name=='bridge_days' else 'Main'
        np.testing.assert_allclose(orig.Main,t[col],rtol=0,atol=1e-8)
        if 'v1' in t:np.testing.assert_allclose(orig.v1,t.v1,rtol=0,atol=1e-8)
    for name,col in [('evidence_controls','contrast'),('gate_days','probe'),('residual_shifts','probe')]:
        for _,t in read(name).groupby(col):
            assert orig.index.equals(keys(t).index)
    u=read('budget_days')
    np.testing.assert_allclose(u.Main,u.amount_gain+u.shape_gain+u.ghi_temp+u.temperature_gain,atol=1e-8)
    np.testing.assert_allclose(u.Main,u.bias_abs+u.cancellation,atol=1e-8)
    v=read('bridge_days')
    np.testing.assert_allclose(v.gain,v.amount+v['shape'],atol=1e-8)
    assert v.neighbors.eq(48).all()
    a=read('evidence_days')
    assert len(a)==n and a.loc[a.history_invariant,'pred'].eq(a.loc[a.history_invariant,'flat_choice']).all()
    assert a.ref_without_history.eq(a.ref).all()
    assert read('support').outside.sum()==0
    assert read('kernel').min_eigenvalue.min()>0
    assert read('observed_states').shape[0]==1095
    pd.testing.assert_frame_equal(read('next_windows'),pending())
    nv,err,cost=check_curves()
    return dict(entries=snapshot['entries'],model_sha256=snapshot['model_sha256'],
        station_days=n,dates=u.date.nunique(),points=nv,dev=int(u.phase.eq('dev').sum()),
        later=int(u.phase.ne('dev').sum()),reserved_unscored=len(pending()),
        log_likelihood_max_diff=check_likelihood(),rounding_max_capacity_ratio=err,
        rounding_max_nmae_diff=cost,overall=u.Main.mean(),gain_v1=v.gain.mean(),
        old_disagreements=int((u.pred!=u.ref).sum()),alt_disagreements=int((u.pred!=u.process_ref).sum()),
        matched_pool_used_48=bool(v.neighbors.eq(48).all()))

if __name__=='__main__':
    print(json.dumps(verify(),indent=2))
