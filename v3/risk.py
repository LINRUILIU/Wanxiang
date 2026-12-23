"""Post-seal simulation. Two unchanged programs, new synthetic training years only."""
from protocol import *
from interface import v3
from freeze import verify, RECORD, utcnow
from scenarios import synthetic, population, SPECS, SYN_SEED, R, SPAN
from concurrent.futures import ProcessPoolExecutor

SEEDS = tuple(range(7010000, 7010128))
LOCATION = OUT/'risk'
PLAN = HERE/'03_压力复验.md'
assert not set(SEEDS).intersection(SYN_SEED+10007*np.arange(R))


def signature():
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in [
        PLAN, Path(__file__).resolve(), RECORD, FIX/'results/support.csv',
        FIX/'results/process_parameters.csv', HERE/'scenarios.py']}


def inputs(x):
    for i, s in enumerate(x.s):
        cap = {'A':8.,'B':15.,'C':25.}[s]
        start = pd.Timestamp('2027-01-01')+pd.Timedelta(days=SPAN+(i%45)*8)
        slots = pd.date_range(start,periods=8*N,freq='15min')
        h = pd.DataFrame(dict(site=s,time=slots[:-N],capacity_mw=cap,
              nwp_ghi=x.hf[i].ravel(),nwp_temp=x.hft[i].ravel(),lmd_ghi=x.hg[i].ravel(),
              lmd_temp=x.ht[i].ravel(),power_mw=x.hy[i].ravel()*cap))
        f = pd.DataFrame(dict(site=s,time=slots[-N:],capacity_mw=cap,
                            nwp_ghi=x.f[i],nwp_temp=x.ft[i]))
        assert list(f)==KNOWN
        yield h, f, cap


def trial(task):
    scenario,seed = task
    train,x,y,actual = synthetic(population(),seed,scenario)
    m2,m3 = v2.fit(train),v3.fit(train)
    assert m2[1] is not None and m3[1] is not None
    for a,b in zip(m2[1][0],m3[1][0]):
        np.testing.assert_array_equal(a,b)
    y2, y3, chosen = [], [], []
    for i,(h,f,cap) in enumerate(inputs(x)):
        y2.append(v2.predict(m2,h,f)/cap)
        y3.append(v3.predict(m3,h,f)/cap)
        _,_,k = v3._correct(m3[1],h,x.f[i],x.ft[i])
        chosen.append(k)
    a,b = loss(np.stack(y2), y.y),loss(np.stack(y3),y.y)
    assert np.isfinite(a+b).all() and len(a)==135
    assert np.all(np.array(chosen)>=0), 'check weather fallback in the simulated generator'
    window = np.tile(np.arange(1,46),3)
    table = pd.DataFrame(dict(scenario=scenario,seed=seed,site=x.s,window=window,
                              chosen=chosen,actual=actual,v2=a,v3=b,gain=a-b))
    return table


def interval(g,w):
    """Ratio of sums over independent training years, retaining empty-event years."""
    totals = g.groupby('seed').gain.agg(['sum','count']).reindex(SEEDS,fill_value=0)
    n = w@totals['count'].to_numpy()
    d = (w@totals['sum'].to_numpy())[n>0]/n[n>0]
    return np.quantile(d,[.025,.975])


def analyze(t,folder):
    assert len(t)==len(SEEDS)*len(SPECS)*135 and t.groupby(['scenario','seed']).size().eq(135).all()
    assert not t.duplicated(['scenario','seed','site','window']).any()
    assert np.allclose(t.gain,t.v2-t.v3,rtol=0,atol=2e-9)
    rng = np.random.default_rng(SEED)
    w = circular_weights(len(SEEDS),1,10000,rng)
    rows,rounds,summary = [],[],[]
    for scenario,sub in t.groupby('scenario'):
        diff = abs(sub.chosen-sub.actual)
        for group,ix in [('all',diff>=0), ('matched',diff==0), ('opposite',diff==2),
                         ('other_miss',diff==1), ('rain_as_clear',(sub.chosen==2)&(sub.actual==0)),
                         ('clear_as_rain',(sub.chosen==0)&(sub.actual==2))]:
            g = sub[ix]
            if len(g)==0:
                rows.append(dict(scenario=scenario,group=group,n=0))
                continue
            l,h = interval(g,w)
            rows.append(dict(scenario=scenario,group=group,n=len(g),training_years=g.seed.nunique(),
               rate=len(g)/len(sub),v2=g.v2.mean(),v3=g.v3.mean(),gain=g.gain.mean(),lower=l,upper=h,
               population_gain=g.gain.sum()/len(sub),worse=(g.gain<0).mean(),
               harmful_p05=g.gain.quantile(.05),v2_error_share=g.v2.sum()/sub.v2.sum()))
        case = sub[(sub.window-1)%4==0]
        assert case.groupby(['seed','site']).size().eq(12).all()
        u=[]
        for seed,g in case.groupby('seed'):
            assert len(g)==36
            d = abs(g.chosen-g.actual)
            row=dict(scenario=scenario,seed=seed,v2=g.v2.mean(),v3=g.v3.mean(),gain=g.gain.mean(),
                     opposite=(d==2).sum(),miss=(d!=0).sum(),worst_change=g.gain.min())
            u.append(row)
        rounds.extend(u)
        v=pd.DataFrame(u)
        for name,r in [('all',v),('no_opposite',v[v.opposite==0]),('with_opposite',v[v.opposite>0])]:
            if len(r):
                summary.append(dict(scenario=scenario,group=name,rounds=len(r),mean=r.gain.mean(),
                               lower_round=r.gain.quantile(.025),upper_round=r.gain.quantile(.975),
                               better=(r.gain>0).sum(),worse=(r.gain<0).sum(),
                               no_miss=(r.miss==0).sum(),opposite=r.opposite.sum()))
    save(rounds,'batches',folder)
    a = save(rows,'events',folder)
    b = save(summary,'batches_summary',folder)
    print(a[a.group.isin(['matched','opposite','all'])].round(5).to_string(index=False))
    print(b[b.group=='all'].round(5).to_string(index=False))


def run(folder=LOCATION,jobs=4):
    verify()
    folder.mkdir(parents=True,exist_ok=False)
    sig = signature()
    dump(dict(sha256=sig,started_utc=utcnow()),folder/'design.json')
    tasks = [(s,seed) for seed in SEEDS for s in SPECS]
    outputs = []
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for i,batch in enumerate(pool.map(trial,tasks,chunksize=1),1):
            outputs.append(batch)
            if i%48==0:
                print(i,'/',len(tasks),'training years done',flush=True)
    assert sig==signature()
    table=save(pd.concat(outputs,ignore_index=True),'days',folder)
    analyze(table,folder)
    dump(dict(finished_utc=utcnow(),sha256={p.name:digest(p) for p in sorted(folder.iterdir())}),
         folder/'result.json')


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--jobs',type=int,default=4)
    run(jobs=ap.parse_args().jobs)
