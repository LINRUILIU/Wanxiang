"""Cross old and new daily energy and shape, holding power conversion fixed."""
from panel import *
from paired import summarize_gain
import solution as v1

def analog_path(m,x,states,choice):
    # Exact v1 reconstruction, plus a single donor-composition intervention.
    co,X,Y,profiles,scale,exponent=m
    assert len(states)==len(X)
    original=[];matched=[];masses=[];counts=[]
    for i,f in enumerate(x.f):
        q=v1.descriptors(f,x.hg[i,-1],exponent)
        d=(X-q)/scale*v1.WEIGHTS
        order=np.argsort(np.sum(d*d,axis=1),kind='stable')
        eligible=order[states[order]==choice[i]]
        mask=f>0
        n=mask.sum()
        def curve(ids):
            adjusted=f*np.median(Y[ids])/q[0]
            mapped=np.zeros(N)
            mapped[mask]=np.interp((np.arange(n)+.5)/n,v1.GRID,np.median(profiles[ids],axis=0))
            mapped*=n*(n/48)**exponent
            return (1-v1.SHARE)*f+v1.SHARE*((1-v1.SHAPE)*adjusted+v1.SHAPE*mapped)
        original.append(curve(order[:v1.K]))
        matched.append(curve(eligible[:v1.K]))
        masses.append(np.bincount(states[order[:v1.K]],minlength=3)/v1.K)
        counts.append(min(len(eligible),v1.K))
    return np.stack(original),np.stack(matched),np.stack(masses),np.array(counts)

def paths(train,p):
    old=v1.fit(train)
    for s,v in old[0].items():np.testing.assert_allclose(v,p.model[0][s],atol=1e-12)
    trained=state_train(p.model,train).reshape(3,-1,3)
    states=trained[:,1:].argmax(-1).ravel()
    original,matched,masses,counts=analog_path(old,p.x,states,p.pick)
    scale=(p.ghat.sum(1)/original.sum(1))[:,None]
    new_amount=original*scale
    new_shape=p.ghat/scale
    out=dict(v1=original,v2=p.ghat,nwp=p.x.f,matched=matched,new_amount=new_amount,new_shape=new_shape)
    return out,masses,counts

def main():
    cases=[]
    refs=read('observed_states')[['date','site','process_ref']]
    for cut,train,p,y,frame in folds():
        components,masses,count=paths(train,p)
        t=frame[KEYS+['phase','pred','ref']].merge(refs,on=['date','site'],how='left',validate='1:1')
        assert np.all(t.date.values==frame.date.values)
        t['neighbors']=count
        t['donor_state']=masses.argmax(1)
        t['consensus']=masses.max(1)
        t['match_rate']=rows(masses,t.process_ref.values)
        for key,g in components.items():
            t[key]=loss(pow_ratio(p.coeff,g,p.x.ft),y.y)
            t[key+'_energy_bias']=100*abs((g-y.g).sum(1))/p.B.sum(1)
        np.testing.assert_allclose(t.v1,frame.v1,atol=1e-8,rtol=0)
        np.testing.assert_allclose(t.v2,frame.Main,atol=1e-8,rtol=0)
        t['gain']=t.v1-t.v2
        t['amount']=.5*(t.v1-t.new_amount+t.new_shape-t.v2)
        t['shape']=.5*(t.v1-t.new_shape+t.new_amount-t.v2)
        t['restrict_gain']=t.v1-t.matched
        t['remaining']=t.matched-t.v2
        np.testing.assert_allclose(t.gain,t.amount+t['shape'],atol=1e-12)
        cases.append(t)
    t=save(pd.concat(cases,ignore_index=True),'bridge_days')
    groups=[('all',np.ones(len(t),bool)),('dev',t.phase=='dev'),('later',t.phase!='dev'),
            ('disagree',t.donor_state!=t.pred),('agree',t.donor_state==t.pred),
            ('donor_correct',t.donor_state==t.process_ref),('donor_wrong',t.donor_state!=t.process_ref)]
    groups.extend([('state_'+str(j),t.process_ref==j) for j in range(3)])
    summary=[]
    for key,ix in groups:
        a=t.loc[ix]
        cols=['v1','v2','nwp','matched','new_amount','new_shape','gain','amount','shape','restrict_gain','remaining',
               'v1_energy_bias','v2_energy_bias','match_rate']
        summary.append(dict(group=key,n=len(a),correct=(a.pred==a.process_ref).sum(),
                   min_neighbors=a.neighbors.min(),gain_contribution=a.gain.sum()/len(t),
                   **a[cols].mean().to_dict()))
    print(save(summary,'bridge_summary').round(4).to_string(index=False))
    table=summarize_gain(t,['gain','amount','shape','restrict_gain','remaining'],'bridge',groups[3:])
    print(table[table.group=='all'][['probe','gain','lower','upper','positive_cuts','min_leave_cut']].round(4).to_string(index=False))

if __name__=='__main__':main()
