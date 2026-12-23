"""Use one power denominator for the simulated forecast and remaining uncertainty.

This is a model-conditional decomposition, not an identified noise lower bound.
All 113 issued forecasts and actions remain fixed, including estimates made
with real earlier observations. Counterfactual draws are not new training years.
"""
from base import *
import conditional as sim
from scoring import draws


def main():
    t,x,power,g,truth=sim.observations()
    levels=t.merge(load('power_levels'),on=KEYS,validate='1:1',how='left')
    pd.testing.assert_frame_equal(levels[KEYS],t)
    diff=(levels.v2-levels['mean']).to_numpy()
    actual=(levels.actual-levels.v2).to_numpy()
    close=lambda x,y:np.testing.assert_allclose(x,y,rtol=0,atol=1e-8)
    close(actual,100*(truth.y-power).mean(1))
    param=read_json(OUT/'nuisance.json')
    summary=load('conditional_summary').set_index('model')
    result=[]
    for name in sim.METHODS:
        daily,a,den=sim.simulate(x,power,g,param,name)
        n=a['power_bias'].shape[1]
        q=a['power_bias']
        noise=daily.bias_var.mean()
        bias=daily.predicted_bias.to_numpy()
        residual=(bias**2).mean()-noise/n
        base=noise+np.mean((diff+bias)**2)-noise/n
        used=base-residual-noise
        close(noise/(noise+residual),summary.loc[name,'modeled_noise_fraction'])
        close(base,((q+diff[:,None])**2).mean())
        close(noise+residual,(q**2).mean())
        gain=1-(q**2).mean(0)/((q+diff[:,None])**2).mean(0)
        lo,hi=interval(gain)
        obs=1-actual@actual/np.sum((diff+actual)**2)
        result.append(dict(model=name,n=len(t),draws=n,base_mse=base,used_mse=used,
            removable_mse=residual,noise_mse=noise,v2_share=used/base,
            remaining_signal_share=residual/base,noise_share=noise/base,
            available_share=1-noise/base,noise_among_v2_errors=noise/(residual+noise),
            actual_v2_share=obs,model_interval_low=lo,model_interval_high=hi,
            model_rank=(gain<obs).mean(),mean_v2_error=np.sqrt(noise+residual),
            possible_rmse_delta=np.sqrt(noise+residual)-np.sqrt(noise)))
    r=save(result,'power_budget')
    print(r[['model','v2_share','remaining_signal_share','noise_share','noise_among_v2_errors',
                  'actual_v2_share','model_interval_low','model_interval_high','model_rank']].round(5).to_string(index=False))
    table=load('rolling_filter_days')
    out=[]
    for name in ['cloud_only','pooled']:
        a,b=[table[table.history==name+'_'+str(j)].sort_values(KEYS,ignore_index=True) for j in (1,7)]
        pd.testing.assert_frame_equal(a[KEYS],b[KEYS])
        W=draws(a)
        for label,g0 in [('all',a),('earlier',a[a.cut.isin(DEV)]),('later',a[a.cut.isin(CHECK)])]:
            g1=b.loc[g0.index]
            w=W[:,g0.index]
            e=g0.residual**2
            delta=e-g1.residual**2
            gain=g0.probe-g1.probe
            x0,x1=interval((w@delta.values)/(w@e.values))
            y0,y1=interval((w@gain.values)/w.sum(1))
            out.append(dict(model=name,group=label,n=len(g0),switched=int((g0.adjustment*g1.adjustment<0).sum()),
                   delta_abs=abs(g0.adjustment-g1.adjustment).mean(),extra_reduction=delta.sum()/e.sum(),
                   lower=x0,upper=x1,point_gain=gain.mean(),gain_lo=y0,gain_hi=y1))
    print(save(out,'beyond_yesterday').round(7).to_string(index=False))


if __name__=='__main__':main()
