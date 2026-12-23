"""Counterfactual substitutions using targets: these numbers are never forecasts."""
from panel import *

def decompose(p,y,frame):
    actual=read('observed_states')[['site','date','process_ref']]
    t=frame.merge(actual,on=['site','date'],how='left',validate='1:1')
    np.testing.assert_array_equal(t.date,frame.date)
    co=p.coeff
    # Evaluate a fixed power map after each replacement. Keep the baseline
    # forecast temperature even with measured irradiance, unless stated otherwise.
    def evaluate(g,temp=None):
        return loss(pow_ratio(co,g,p.x.ft if temp is None else temp),y.y)
    est=p.ghat
    e=p.pred-y.y
    assert np.all((est.sum(1)>0)&(y.g.sum(1)>0))
    ratio=(y.g.sum(1)/est.sum(1))[:,None]
    amount=est*ratio
    shape=y.g/ratio
    np.testing.assert_allclose(amount.sum(1),y.g.sum(1))
    np.testing.assert_allclose(shape.sum(1),est.sum(1))
    paths=loss(p.powers,y.y[:,None,:])
    r=t.process_ref.to_numpy(int)
    ref=t.ref.to_numpy(int)
    base=loss(p.pred,y.y)
    la,ls,lg=evaluate(amount),evaluate(shape),evaluate(y.g)
    lt=evaluate(est,y.t)
    lgt=evaluate(y.g,y.t)
    d=100*e.mean(1)
    gain_a=.5*(base-la+ls-lg)
    gain_s=.5*(base-ls+la-lg)
    assert (abs(d)<=base+1e-12).all()
    np.testing.assert_allclose(base,gain_a+gain_s+lg)
    ex=p.B.mean(1)/1000
    data=t[KEYS+['phase','ref','process_ref','pred','Main','v1','MixtureMedian','NoDailyLevel','NoWithinDay','NoHistory']].copy()
    return data.assign(same=(r==p.pick),exposure=ex,day_length=p.length,measured_over_est=ratio.ravel(),
        share_solar_loss=base/ex,bias=d,bias_abs=abs(d),cancellation=base-abs(d),
        original_ref=rows(paths,ref),process=rows(paths,r),best_curve=paths.min(1),
        best_state=paths.argmin(1),amount=la,shape=ls,ghi=lg,temp_only=lt,ghi_temp=lgt,
        amount_gain=gain_a,shape_gain=gain_s,temperature_gain=lg-lgt,
        process_gain=base-rows(paths,r),original_gain=base-rows(paths,ref),
        hindsight_gain=base-paths.min(1),prior_gain=t.NoHistory-base,
        within_gain=t.NoWithinDay-base,level_gain=t.NoDailyLevel-base,
        power_noise_abs=100*abs((pow_ratio(co,y.g,y.t)-y.y).mean(1)),
        net_v1=t.v1-base)

def summarize(t):
    total=t.Main.sum()
    out=[]
    cols=['v1','Main','net_v1','bias','bias_abs','cancellation','original_ref','process',
          'best_curve','amount','shape','ghi','temp_only','ghi_temp','amount_gain',
          'shape_gain','temperature_gain','process_gain','original_gain','hindsight_gain',
          'prior_gain','within_gain','level_gain','power_noise_abs','exposure','share_solar_loss']
    for group in ([],['phase'],['ref'],['process_ref'],['site'],['same'],['process_ref','same'],
             ['phase','process_ref'],['site','process_ref'],['cut']):
        for key,u in t.groupby(group) if group else [((),t)]:
            if not isinstance(key,tuple):key=(key,)
            row=dict(group='+'.join(group) or 'overall',n=len(u),share_n=len(u)/len(t),
                     share_error=u.Main.sum()/total,mae_contribution=u.Main.sum()/len(t),
                     share_amount=u.amount_gain.sum()/u.Main.sum(),share_shape=u.shape_gain.sum()/u.Main.sum(),
                     p90=u.Main.quantile(.9),p95=u.Main.quantile(.95),p99=u.Main.quantile(.99),worst=u.Main.max())
            row.update(dict(zip(group,key)))
            row.update(u[cols].mean().to_dict())
            out.append(row)
    return save(out,'budget_summary')

def exposure_effect(t):
    # Decompose each gap to the dev group in weather mix P, average
    # exposure E, and loss per unit exposure R. Mean loss equals sum P*E*R.
    from itertools import permutations
    def stats(u):
        group=u.groupby('process_ref')
        s=group.Main.sum()
        assert len(s)==3
        return np.stack((group.size()/len(u),group.exposure.mean(),s/group.exposure.sum()))
    def value(m):return m.prod(0).sum()
    tab=[]
    for key,baseline in [('phase','dev'),('site','A')]:
        a=stats(t.loc[t[key]==baseline])
        for target,u in t.groupby(key):
            b=stats(u)
            effects=np.zeros(3)
            for perm in permutations(range(3)):
                c=a.copy()
                for j in perm:
                    y=value(c)
                    c[j]=b[j]
                    effects[j]+=(value(c)-y)/6
            np.testing.assert_allclose(effects.sum(),value(b)-value(a),atol=1e-10)
            tab.append(dict(by=key,baseline=baseline,target=target,n=len(u),
               days=u.date.nunique(),error=value(b),difference=value(b)-value(a),
               weather_mix=effects[0],sun_exposure=effects[1],residual_rate=effects[2],
               mean_exposure=u.exposure.mean(),standardized_with_baseline_mix_and_sun=value(np.stack([a[0],a[1],b[2]]))))
    return save(tab,'exposure_effect')

def main():
    t=save(pd.concat([decompose(p,y,frame) for _,_,p,y,frame in folds()],ignore_index=True),'budget_days')
    table=summarize(t)
    q=exposure_effect(t)
    print(table[table.group.isin(['overall','process_ref','phase','same'])][
        ['group','process_ref','phase','same','n','share_error','Main','bias_abs','process','amount','shape','ghi','temp_only','ghi_temp','amount_gain','shape_gain','level_gain','within_gain']].round(5).to_string(index=False))
    print(q.round(4).to_string(index=False))
    print(t[~t.same][['site','date','Main','process','amount','shape','bias_abs']].round(4).to_string(index=False))

if __name__=='__main__':main()
