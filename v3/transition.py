"""Prequential jump-rate check. This test uses weather alone, not the four power errors."""
from protocol import *

def rates(d):
    n=len(d)//(N*3)
    _,_,g,t,_=arrays(d)
    report=[]
    for cut in range(45,n,32):
        sub=prefix(d,cut)
        model=v2.fit(sub)
        A,pi=model[1][0][-2:]
        idx=np.arange(cut,min(cut+32,n))
        daily=np.concatenate([idx+j*n for j in range(3)])
        hist=daily[:,None]+np.arange(-7,0)
        previous=panel.state_emission(model,g[hist],t[hist])
        yesterday=v2._filter(previous,A,pi)[:,-1]
        state=yesterday.argmax(1)
        forecast=yesterday@A
        today=panel.state_emission(model,g[daily],t[daily])
        obs=panel.norm(today*forecast)
        q=obs.argmax(1)
        independent=panel.norm(today*pi).argmax(1)
        for i in range(len(daily)):
            s=state[i]
            report.append(dict(cut=cut,day=int(daily[i]%n+1),site='ABC'[daily[i]//n],
                  previous=NAMES[s],reference=NAMES[q[i]],eligible=s!=1,
                  rate=forecast[i,2-s] if s!=1 else 0.,jump=int(abs(s-q[i])==2),
                  alt_jump=int(abs(s-independent[i])==2)))
    return pd.DataFrame(report).sort_values(['day','site'],ignore_index=True)

def test(t):
    out=[];rng=np.random.default_rng(SEED)
    for period,sub in [('all',t),('first',t[t.day<=125]),('second',t[t.day>125]),*t.groupby('cut')]:
        d=sub.groupby('day')[['eligible','rate','jump','alt_jump']].sum()
        w=circular_weights(len(d),7,10000,rng)
        y=d.jump.sum();mu=d.rate.sum()
        boot=w@((d.jump-d.rate).values)/np.maximum(1,w@d.eligible.values)
        lo,hi=np.quantile(boot,[.025,.975])
        out.append(dict(period=str(period),eligible=d.eligible.sum(),observed=y,alternate=d.alt_jump.sum(),expected=mu,
           gap=(y-mu)/d.eligible.sum(),lower=lo,upper=hi))
    r=save(out,'prior_rates')
    # Predeclared criterion: both periods plus a positive block interval.
    ok=(r.iloc[1:3].gap>0).all() and r.lower.iloc[0]>0
    return r,bool(ok)

def main():
    t=save(rates(load_data(205)),'prior_events')
    report,eligible=test(t)
    print(report.round(5).to_string(index=False))
    print('Jump calibration eligible:',eligible)
    dump(dict(development_days=205,warmup=45,periods=[80,80],eligible=eligible),OUT/'prior_decision.json')

if __name__=='__main__':main()
