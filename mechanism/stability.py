"""Quantify the dependence of conclusions on a handful of dates and references."""
from panel import *
from paired import summarize_gain

def main():
    t=read('budget_days')
    e=read('evidence_days')
    controls=read('evidence_controls')
    cols=['full','raw_sd','raw_pair','level_only','reordered','daylight','dark','day32','night32','roughness_only']
    ab=controls.pivot(index=KEYS,columns='contrast',values='mae')[cols].reset_index()
    x=t.merge(e[KEYS+['history_invariant','prev','confidence','history_changed','prior_disagrees']],on=KEYS,validate='1:1')
    x=x.merge(ab,on=KEYS,validate='1:1')
    np.testing.assert_allclose(x.Main,x.full,atol=1e-8,rtol=0)
    for name in cols[1:]:x[name]-=x.Main
    x['hedge_gain']=x.Main-x.MixtureMedian
    x['shape_over_amount']=x.shape_gain-x.amount_gain
    x['gate_given']=x.Main-x.process
    x['shape_minus_level']=x.within_gain-x.level_gain
    x['original_gate_gain']=x.Main-x.original_ref
    x['alternative_switch']=x.prev!=x.process_ref
    x['process_error']=x.process_ref!=x.pred
    x['v2_error']=x.ref!=x.pred
    x['state']=x.process_ref
    assert x.date.nunique()==135 and (x.groupby('date').size()==3).all()
    bad_dates=x.loc[x.process_error,'date'].unique()
    masks=[('old_mixed',x.ref==1),('matched',~x.process_error),
      ('without_bad_dates',~x.date.isin(bad_dates)),('stable',~x.alternative_switch),
      ('switch',x.alternative_switch),('movable',~x.history_invariant),
      ('mixed_dev',(x.state==1)&(x.phase=='dev')),('mixed_later',(x.state==1)&(x.phase!='dev'))]
    masks.extend([('state_'+str(j),x.state==j) for j in range(3)])
    checks=['net_v1','prior_gain','hedge_gain','within_gain','level_gain','gate_given',
            'shape_over_amount','amount_gain','shape_gain','shape_minus_level','original_gate_gain']+cols[1:]
    out=summarize_gain(x,checks,'stability',masks)
    records=[]
    for name,mask in [('all',x.Main>=0),('dev',x.phase=='dev'),('later',x.phase!='dev')]+masks:
        d=x.loc[mask]
        records.append(dict(group=name,n=len(d),dates=d.date.nunique(),mae=d.Main.mean(),
                   error_fraction=d.Main.sum()/x.Main.sum(),errors=d.process_error.sum(),
                   old_errors=d.v2_error.sum(),changes=d.history_changed.sum(),agree=(~d.process_error).mean(),
                   **d[checks].mean().to_dict()))
    save(records,'stability_groups')
    q=out[(out.group=='all')|((out.group=='state_1')&out.probe.isin(['within_gain','shape_over_amount','level_gain']))]
    print(q[['group','probe','gain','lower','upper','positive_cuts','min_leave_cut','max_leave_cut']].round(5).to_string(index=False))

if __name__=='__main__':main()
