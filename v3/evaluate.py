"""Paired evaluation of two sealed course programs. No candidate search."""
from protocol import *
from interface import predict_pairs
from freeze import verify, RECORD, ASSESS, utcnow

STAGES = ('dev', 'review', 'new')
REPS = 10000
TRACES = 'forecasts.npz'


def calendar():
    frames = []
    for stage in STAGES:
        t = schedule(stage)
        if 'phase' not in t:
            t['phase'] = stage
        frames.append(t.assign(stage=stage))
    u = pd.concat(frames, ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert u.shape[0] == 675 and u.groupby('cut').size().eq(75).all()
    assert not u.duplicated(['site','date']).any()
    return u[KEYS+['offset','stage','phase']]


def forecasts(folder):
    """Write every prediction first. No target-day observation enters the archive."""
    manifest = verify()
    folder.mkdir(exist_ok=False, parents=True)
    cal = calendar()
    data = load_data(365)
    log, outputs = [], []
    for cut, t in cal.groupby('cut', sort=True):
        train = prefix(data, int(cut))
        pairs = split(data, t)[0]
        bundle, stat = predict_pairs(train, pairs)
        log.append(dict(cut=int(cut), **stat))
        outputs.append(bundle)
    arrays_out = {key:np.concatenate([b[key] for b in outputs]) for key in outputs[0]}
    arrays_out['keys'] = cal[KEYS].astype(str).to_numpy(dtype=str)
    with (folder/TRACES).open('xb') as fp:
        np.savez_compressed(fp, **arrays_out)
    save(log, 'interface_all', folder)
    meta = dict(frozen_utc=manifest['frozen_utc'], freeze_hash=digest(RECORD),
                forecasts_utc=utcnow(), traces_sha256=digest(folder/TRACES),
                points=int(len(cal)*N), forecast_unit='fraction of site capacity',
                arrays=list(arrays_out))
    dump(meta, folder/'forecast_record.json')
    return meta


def score_days(folder):
    """Add measurements and retrospective weather references only after prediction."""
    verify()
    t = calendar()
    record = json.loads((folder/'forecast_record.json').read_text(encoding='utf-8'))
    assert digest(folder/TRACES) == record['traces_sha256']
    assert digest(RECORD) == record['freeze_hash']
    with np.load(folder/TRACES,allow_pickle=False) as z:
        np.testing.assert_array_equal(z['keys'],t[KEYS].astype(str).to_numpy(dtype=str))
        obs = split(load_data(365), t)[1]
        truth = targets(obs)
        for j in [2,3]:
            y, g, temp = z[f'v{j}'], z[f'g{j}'], z[f't{j}']
            assert y.shape == g.shape == temp.shape == truth.y.shape == (675,N)
            t[f'v{j}'] = loss(y, truth.y)
            t[f'bias{j}'] = 100*(y-truth.y).mean(1)
            t[f'ghi{j}'] = abs(g-truth.g).mean(1)
            t[f'temp{j}'] = panel.weighted_mean(abs(temp-truth.t),z['env'])
        t['gain'] = t.v2-t.v3
        t['shift'] = loss(z['v3'],z['v2'])
        t['weather'] = np.array(NAMES)[z['chosen']]
        t['confidence'] = z['q'].max(1)
    for _, u in t.groupby('stage'):
        verify_v2(u)
    reference = pd.read_csv(FIX/'results/observed_states.csv',usecols=['site','date','process_ref'])
    t = t.merge(reference, on=['site','date'],how='left',validate='1:1')
    assert t.process_ref.isin(range(3)).all()
    t['reference'] = np.array(NAMES)[t.pop('process_ref').to_numpy(dtype=int)]
    t['different'] = t.weather != t.reference
    old = pd.read_csv(FIX/'results/budget_days.csv')
    historical = old.loc[old.pred!=old.process_ref, 'date']
    assert len(historical)==4
    t['old_disagreement_date'] = t.date.isin(historical)
    assert t[t.stage!='new'].different.sum()==4
    return t


def weights(t):
    """Paired draws. Preserve simultaneous sites and shared cutoffs across groups."""
    rng = np.random.default_rng(SEED)
    w = np.zeros((REPS, len(t)), dtype=np.int16)
    for cut in DEV:
        columns = np.flatnonzero(t.cut == cut)
        dates, rank = np.unique(t.date.iloc[columns], return_inverse=True)
        assert len(dates) == 25
        w[:, columns] = circular_weights(25, 7, REPS, rng)[:,rank]
    columns = np.flatnonzero(t.cut.isin(CHECK))
    ix = np.searchsorted(CHECK, t.cut.iloc[columns].to_numpy())
    w[:, columns] = circular_weights(len(CHECK), 1, REPS, rng)[:,ix]
    assert (w.sum(1)==len(t)).all()
    return w


def metric(u):
    n = len(u)
    x, y, d = u.v2.to_numpy(), u.v3.to_numpy(), u.gain.to_numpy()
    k = int(np.ceil(.05*n))
    ix, iy = np.argsort(-x, kind='stable')[:k], np.argsort(-y, kind='stable')[:k]
    by_date = u.groupby('date').gain.sum()
    best_day = by_date.idxmax()
    return dict(n=n, dates=len(by_date), v2=x.mean(), v3=y.mean(), gain=d.mean(),
        relative_pct=100*d.mean()/x.mean(), median_gain=np.median(d),
        wins=(d>1e-9).sum(), losses=(d< -1e-9).sum(), min_gain=d.min(), max_gain=d.max(),
        drop_best_day=u.loc[u.date!=best_day,'gain'].mean(),
        drop_best_case=(d.sum()-d.max())/(n-1) if n>1 else np.nan,
        p95_v2=np.quantile(x,.95), p95_v3=np.quantile(y,.95),
        worst_v2=x.max(),worst_v3=y.max(), tail_count=k,
        es95_v2=x[ix].mean(), es95_v3=y[iy].mean(), es95_gain=x[ix].mean()-y[iy].mean(),
        old_tail_gain=d[ix].mean(), old_tail_mass=x[ix].sum()/x.sum(),
        new_tail_mass=y[iy].sum()/y.sum(), overlap=len(set(ix).intersection(iy)),
        disagreements=u.different.sum(), ghi2=u.ghi2.mean(), ghi3=u.ghi3.mean(),
        temp2=u.temp2.mean(), temp3=u.temp3.mean(), shift=u['shift'].mean())


def tail_means(values, weights, k):
    """Tail mean in each block bootstrap sample, respecting repeat counts."""
    order = np.argsort(-values)
    w = weights[:,order]
    rank = np.cumsum(w,axis=1,dtype=np.int16)
    take = np.clip(k-rank+w,0,w)
    assert (take.sum(1)==k).all()
    return take@values[order]/k


def interval(u,w):
    a = w[:,u.index.to_numpy()]
    assert (a.sum(1)==len(u)).all()
    k = int(np.ceil(.05*len(u)))
    delta = a@u.gain.to_numpy()/len(u)
    tail = tail_means(u.v2.to_numpy(), a, k) - tail_means(u.v3.to_numpy(), a, k)
    l, h = np.quantile(delta,[.025,.975])
    tl, th = np.quantile(tail,[.025,.975])
    return dict(lower=l,upper=h,tail_lower=tl,tail_upper=th)


def stages(t):
    return [('dev',t[t.stage=='dev']),('review',t[t.stage=='review']),('new',t[t.stage=='new']),
            ('old',t[t.stage!='new']),('later',t[t.stage!='dev']),('all',t),('default',t[t.phase=='default'])]


def conditionals(u):
    tail = u.nlargest(int(np.ceil(.05*len(u))),'v2')
    conditions = [('no_old_dates',u[~u.old_disagreement_date]),
                  ('same_weather',u[~u.different]),
                  ('same_weather_dates',u[~u.date.isin(u.loc[u.different,'date'])]),
                  ('outside_old_tail',u.drop(tail.index)),
                  ('outside_old_tail_dates',u[~u.date.isin(tail.date)]),
                  ('old_tail',tail),('different',u[u.different])]
    for name, sub in conditions:
        if len(sub):
            yield name, sub


def recommendation(primary, checks):
    clean = checks[(checks.group=='new') & (checks.subset=='same_weather_dates')].iloc[0]
    r = primary[primary.group=='new'].iloc[0]
    support = dict(positive_mean=r.gain>0, majority_positive=r.positive_cuts>=3,
                   without_best_day=r.drop_best_day>0, without_any_one_cut=r.leave_min>0,
                   lower_positive=r.lower>0)
    tail = dict(es95=r.es95_gain>0,p95=r.p95_v2>r.p95_v3,clean_es95=clean.es95_gain>=0)
    return dict(primary_stage='new', selected='v3' if all(support.values()) else 'v2',
                support={k:bool(v) for k,v in support.items()},
                tail={k:bool(v) for k,v in tail.items()},tail_direction=all(tail.values()))


def summarize(t, folder):
    assert t.index.equals(pd.RangeIndex(len(t)))
    w = weights(t)
    primary, strata, checks, cuts, tails = [], [], [], [], []
    for group, u in stages(t):
        stats = metric(u)
        if group != 'default':
            stats.update(interval(u,w))
        fold = u.groupby('cut').gain.mean()
        leave = []
        for cut, part in u.groupby('cut'):
            omit = u.loc[u.cut!=cut, 'gain'].mean()
            leave.append(omit)
            cuts.append(dict(group=group,cut=cut,leave_out=omit,**metric(part)))
        primary.append(dict(group=group,cut_count=len(fold),positive_cuts=(fold>0).sum(),
                            leave_min=min(leave),leave_max=max(leave),**stats))
        for by in ('site','weather','reference'):
            for name, sub in u.groupby(by):
                strata.append(dict(group=group,kind=by,label=name,**metric(sub)))
        for name, sub in conditionals(u):
            checks.append(dict(group=group,subset=name,**metric(sub)))
        k = stats['tail_count']
        entries = u[KEYS+['weather','reference','confidence','different','v2','v3','gain']].copy()
        for name in ('v2','v3'):
            entries['rank_'+name] = entries[name].rank(ascending=False,method='first').astype(int)
        mask = (entries.rank_v2<=k) | (entries.rank_v3<=k) | entries.different
        tails.append(entries[mask].assign(group=group,k=k))
    main = save(primary, 'primary', folder)
    sensitivity = save(checks, 'sensitivity', folder)
    save(cuts, 'by_cut', folder)
    save(strata, 'by_group', folder)
    save(pd.concat(tails,ignore_index=True),'tails',folder)
    result = recommendation(main, sensitivity)
    dump(result,folder/'choice.json')
    return main,result


def score(folder):
    if (folder/'days.csv').exists():
        raise FileExistsError('Use a fresh scratch folder for reproducibility checks.')
    t = score_days(folder)
    save(t,'days',folder)
    report, decision = summarize(t,folder)
    dump(dict(scored_utc=utcnow(),sha256={p.name:digest(p) for p in sorted(folder.iterdir())}),
         folder/'score_record.json')
    print(report[['group','n','v2','v3','gain','lower','upper','positive_cuts','leave_min',
                  'drop_best_day','es95_v2','es95_v3','tail_lower','tail_upper']].round(6).to_string(index=False))
    print(decision)


def run():
    if not __debug__:
        raise RuntimeError('Run this check without -O')
    if sys.argv[1:]==['--predict']:
        print(forecasts(ASSESS))
    elif sys.argv[1:]==['--score']:
        score(ASSESS)
    else:
        print('Choose --predict after sealing, then --score. These steps never replace an existing run.')


if __name__=='__main__':
    run()
