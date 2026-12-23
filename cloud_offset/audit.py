"""Independent numerical and chronological checks of the archived analysis."""
from base import *
import gaussian as gj
from day_memory import parameters_for
from scipy.linalg import solve_triangular
import argparse


def close(a,b,atol=1.e-8):
    np.testing.assert_allclose(a,b,rtol=0,atol=atol)


def raw_check():
    t=load('all_forward')
    assert len(t)==675 and t.date.nunique()==225 and t.groupby('date').size().eq(3).all()
    assert t.groupby(['cut','site']).size().eq(25).all()
    assert not t.duplicated(['site','date']).any()
    assert sorted(t.cut.unique())==list(DEV+CHECK)
    assert (pd.to_datetime(t.date).dt.dayofyear==t.cut+t.offset+1).all()
    assert t.offset.between(7,31).all()
    raw=pd.read_csv(STUDENT/'train.csv',parse_dates=['time']).sort_values(['site','time'])
    raw['date']=raw.time.dt.strftime('%Y-%m-%d')
    assert (raw.groupby(['site','date']).size()==96).all()
    assert not raw.duplicated(['site','time']).any()
    keys=pd.MultiIndex.from_frame(raw.iloc[::96][['site','date']])
    idx=keys.get_indexer(pd.MultiIndex.from_frame(t[['site','date']]))
    assert min(idx)>=0
    def day(col):return raw[col].to_numpy(float).reshape(-1,96)[idx]
    power=day('power_mw')/day('capacity_mw')
    with np.load(ASSESSED/'forecasts.npz',allow_pickle=False) as a:
        i=pd.MultiIndex.from_arrays(a['keys'].T).get_indexer(pd.MultiIndex.from_frame(t[KEYS].astype(str)))
        assert min(i)>=0 and len(np.unique(i))==len(t)
        assert (t.pick==a['chosen'][i]).all()
        base=a['v2'][i]
        ratio=power-base
        assert np.all((base>=0)&(base<=1))
        close(100*abs(ratio).mean(1),t.nmae)
        close(100*ratio.mean(1),t.power_bias)
        close(t.v2,t.nmae)
        close(t.v2_power,100*base.mean(1))
        f,ft=day('nwp_ghi'),day('nwp_temp')
        _,env,length,_=v2._cloud(f,ft)
        close(env,a['env'][i])
        close(length,t.length)
        scale=1000*(length/48)**1.2*env.sum(1)
        close(t.actual,day('lmd_ghi').sum(1)/scale)
        close(t.raw_f,f.sum(1)/scale)
        close(t.raw_bias,t.actual-t.raw_f)
        close(t.g_resid,t.actual-a['g2'][i].sum(1)/scale)
    c=t[t.pick==1].reset_index(drop=True)
    pd.testing.assert_frame_equal(c,load('cloud_forward'))
    assert len(c)==231 and len(c[c.cut.isin(CHECK)])==113
    masks=(c.cut.isin(DEV),c.cut.isin(CHECK))
    assert c.no_history.eq(1).all()
    scores=load('forward_scores').query('group=="all"')
    truth={'energy':'actual','gap':'raw_bias','power':'power_bias','g':'g_resid'}
    for row in scores.itertuples():
        y=c[truth[row.kind]]
        baseline=c[row.kind+'__mean'] if row.kind in ('energy','gap') else 0.
        delta=y-c[row.kind+'__'+row.method]
        close(row.r2,1-np.dot(delta,delta)/np.sum((y-baseline)**2))
        if row.kind=='power':close(row.point_gain,(c.nmae-c['point__'+row.method]).mean())
    r=load('rolling_filter_days')
    assert len(r)==len(c)*5
    for row in load('rolling_filter_scores').query('group=="all"').itertuples():
        data=c.merge(r[r.history==row.history],on=KEYS,validate='1:1',suffixes=('','_new'))
        assert len(data)==len(c)
        close(data.power_bias,data.raw_bias_new)
        close(row.mse_reduction,1-(data.residual**2).sum()/(data.power_bias**2).sum())
        close(row.point_gain,(data.nmae-data.probe).mean())
    cond=load('conditional_days')
    for row in load('conditional_summary').itertuples():
        u=cond[cond.model==row.model]
        actual=c[masks[1]].merge(u,on=KEYS,validate='1:1')
        assert len(u)==len(actual)==113
        close(actual.actual_bias,actual.power_bias)
        close(row.bias_mae_obs,actual.power_bias.abs().mean())
        v=u.bias_var.mean()
        close(row.modeled_noise_fraction,v/(v*(1-1/row.draws)+(u.predicted_bias**2).mean()))
    return dict(forecast_days=len(t),forecast_dates=t.date.nunique(),cloud_days=len(c),
                cloud_early=int(masks[0].sum()),cloud_late=int(masks[1].sum()),
                nwp_only_extra=int((t.no_history==1).sum())-len(c))


def math_check():
    d=descriptive()
    i=d.k==1
    assert i.sum()==375 and (i&(d.day>START)).sum()==153
    t,c,o=parameters_for('shared_general')[1]
    # Test off the fitted optimum so the derivative has nontrivial size.
    t=t+np.array([.1,-.1,.05,-.03,.02,.015,.03,-.02,.01,-.01,0.])
    indices=np.flatnonzero(i)[::22]
    blocks=gj.blocks(d.a[indices],d.z[indices],d.mask[indices])
    val,g=gj.likelihood(t,blocks,c,o)
    def direct(x):
        mu,K=gj.kernel(x,c,o)
        result=0.
        for b in blocks:
            L=np.linalg.cholesky(K[np.ix_(b.pos,b.pos)])
            v=solve_triangular(L,(b.x-mu[b.pos]).T,lower=True)
            result+=len(b.x)*(np.log(np.diag(L)).sum()+.5*len(b.pos)*np.log(2*np.pi))+.5*(v*v).sum()
        return result
    exact=direct(t)
    close(val,exact)
    h=1e-5
    numeric=np.array([(direct(t+h*v)-direct(t-h*v))/(2*h) for v in np.eye(len(t))])
    error=np.max(abs(numeric-g)/(1+abs(g)))
    assert error<1.e-5,error
    eq=load('equivalents').query('variant!="ordinary_mean"')
    assert eq.max_cov_difference.max()<1e-11 and eq.operator_difference.max()<1e-10
    assert eq.groupby(['weather','period']).level_explained.std().max()<1e-10
    a=load('allocation').query('model=="shared_general"')
    close(a.day_share+a.fast_share+a.slow_share,1.)
    close(a.level_remaining*a.var_level,a.sd_level_given**2)
    sim=load('recovery')
    assert sim.n.eq(48).all()
    return dict(cloud_descriptive=int(i.sum()),cloud_later=int((i&(d.day>START)).sum()),
        gradient_max_scaled_error=float(error),likelihood_abs_error=float(abs(val-exact)),
        covariance_max_error=float(eq.max_cov_difference.max()),simulation_replicates=int(sim.n.min()))


def power_check():
    p=load('power_levels').sort_values(KEYS,ignore_index=True)
    f=load('cloud_forward').sort_values(KEYS,ignore_index=True)
    pd.testing.assert_frame_equal(p[KEYS],f[KEYS])
    close(p.v2,f.v2_power)
    close(p.actual,p.v2+f.power_bias)
    stats=load('power_scores')
    for row in stats.query('group=="all" and unit=="capacity"').itertuples():
        s=(p.actual-p[row.base])**2
        close(row.r2,1-((p.actual-p[row.method])**2).sum()/s.sum())
    a=load('power_budget')
    c=load('conditional_days')
    for row in a.itertuples():
        t=p.merge(c[c.model==row.model],on=KEYS,validate='1:1')
        assert len(t)==row.n==113
        close(row.noise_mse,t.bias_var.mean())
        close(row.base_mse,((t.v2+t.predicted_bias-t['mean'])**2+t.bias_var*(1-1/row.draws)).mean())
        close(row.v2_share+row.remaining_signal_share+row.noise_share,1.)
        close(row.noise_among_v2_errors,row.noise_share/(1-row.v2_share))
        close(row.actual_v2_share,1-((t.actual-t.v2)**2).sum()/((t.actual-t['mean'])**2).sum())
    r=load('rolling_filter_days').query('history=="cloud_only_7"')
    t=load('power_directions').query('group=="all" and history=="cloud_only_7"').iloc[0]
    assert t.hits==int((r.raw_bias*r.adjustment>0).sum())
    close((t.hits*t.right_gain+(t.n-t.hits)*t.wrong_gain)/t.n,(r.v2-r.probe).mean())
    return dict(scenarios=len(a),power_level_cases=len(p),filter_direction_hits=int(t.hits))


def main(record=False):
    assert __debug__
    assert OUT.resolve()==(HERE/'results').resolve()
    manifest=read_json(HERE/'replay.json')
    assert {p.name:digest(p) for p in OUT.iterdir() if p.suffix in ('.csv','.json')}==manifest['sha256_outputs']
    for n,h in manifest['sha256_inputs'].items():assert digest(HERE/n)==h,n
    result=dict(archives=check(),observations=raw_check(),numerical=math_check(),power=power_check(),
                byte_identical=manifest['recomputed_byte_identical'])
    if record:pv.dump(result,HERE/'validation.json')
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--record',action='store_true')
    main(p.parse_args().record)
