"""Audit locked forecasts and account for errors. This script makes no predictions."""
from protocol import *
from freeze import ASSESS, STUDENT, verify
from evaluate import TRACES

DIAG = OUT/'diagnosis'


def independent_check(t):
    # Join by site and exact 15-minute timestamp, independently of the offset-based splitter.
    df = pd.read_csv(STUDENT/'train.csv',parse_dates=['time']).set_index(['site','time'])
    assert df.index.is_unique and not t.duplicated(['site','date']).any()
    time = pd.to_datetime(t.date).to_numpy()[:,None]+np.arange(N)*np.timedelta64(15,'m')
    index = pd.MultiIndex.from_arrays([t.site.repeat(N),time.ravel()],names=['site','time'])
    source = df.loc[index]
    actual = source.power_mw.to_numpy()
    cap = source.capacity_mw.to_numpy()
    assert np.all(source.index.get_level_values('time').to_numpy()==time.ravel())
    errors = {}
    with np.load(ASSESS/TRACES,allow_pickle=False) as pred:
        np.testing.assert_array_equal(pred['keys'],t[KEYS].astype(str).to_numpy(dtype=str))
        np.testing.assert_array_equal(pred['q'].argmax(1),pred['chosen'])
        np.testing.assert_array_equal(np.array(NAMES)[pred['chosen']],t.weather)
        for j in (2,3):
            p = pred[f'v{j}'].ravel()*cap
            assert np.isfinite(p).all() and ((p>=0)&(p<=cap)).all()
            assert (p[source.nwp_ghi.to_numpy()==0]==0).all()
            e = (100*(p-actual)/cap).reshape(len(t),N)
            mae = abs(e).mean(1)
            np.testing.assert_allclose(mae,t[f'v{j}'],rtol=0,atol=1e-9)
            np.testing.assert_allclose(e.mean(1),t[f'bias{j}'],rtol=0,atol=1e-9)
            np.testing.assert_allclose(t[f'ghi{j}'],abs(pred[f'g{j}'].ravel()-source.lmd_ghi.to_numpy()).reshape(-1,N).mean(1),rtol=0,atol=1e-8)
            errors[f'v{j}'] = float(np.max(abs(mae-t[f'v{j}'])))
            t[f'v{j}'] = mae
            t[f'net{j}'] = abs(e.mean(1))
            t[f'cancel{j}'] = np.maximum(0,mae-abs(e.mean(1)))
    np.testing.assert_allclose(t.gain,t.v2-t.v3,rtol=0,atol=1e-9)
    t['gain'] = t.v2-t.v3
    return errors


def part(g,d):
    r = dict(n=len(g),weight=len(g)/len(d),v2=g.v2.mean(),v3=g.v3.mean(),gain=g.gain.mean(),
             weighted_gain=g.gain.sum()/len(d),reference_disagreements=g.different.sum())
    for j in [2,3]:
        value = g[f'v{j}'].sum()
        r[f'mass{j}'] = value/d[f'v{j}'].sum()
        r[f'net{j}'] = g[f'net{j}'].mean()
        r[f'net_share{j}'] = g[f'net{j}'].sum()/value
        r[f'cancel{j}'] = g[f'cancel{j}'].mean()
    r['net_gain'] = r['net2']-r['net3']
    r['cancel_gain'] = r['cancel2']-r['cancel3']
    assert abs(r['gain']-r['net_gain']-r['cancel_gain'])<1e-9
    return r


def audit(folder=DIAG):
    verify()
    t = load('days',ASSESS)
    errors = independent_check(t)
    accounting,tail,station = [],[],[]
    for key,d in [('old',t[t.stage!='new']),('all',t),*t.groupby('stage')]:
        for name,g in [('总计',d),*d.groupby('reference')]:
            accounting.append(dict(group=key,weather=name,**part(g,d)))
        for (s,w),g in d.groupby(['site','reference']):
            station.append(dict(group=key,site=s,weather=w,**part(g,d)))
        for pct in (5,10):
            k = int(np.ceil(len(d)*pct/100.))
            for j in [2,3]:
                selected=d.nlargest(k,f'v{j}')
                for tag,g in [('tail',selected),('outside',d.drop(selected.index))]:
                    row = dict(group=key,selection=f'v{j}',percent=pct,subset=tag,**part(g,d),
                               **{state:(g.reference==state).sum() for state in NAMES})
                    cm = g[g.reference==NAMES[1]]
                    row['cloud_mass2']=cm.v2.sum()/d.v2.sum()
                    row['cloud_mass3']=cm.v3.sum()/d.v3.sum()
                    tail.append(row)
    a=save(accounting,'weather',folder)
    save(tail,'tail_budget',folder)
    save(station,'sites',folder)
    dump(dict(verified_points=len(t)*N,max_difference=errors),folder/'check.json')
    return a


if __name__=='__main__':
    print(audit().query("group in ['old','new','all']").round(6).to_string(index=False))
