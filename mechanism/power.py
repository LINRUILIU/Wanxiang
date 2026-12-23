"""Separate conversion variability from irradiance errors using split daylight halves."""
from panel import *
from paired import summarize_gain

def multiplier(reference,obs,mask=1.):
    return ((obs-reference)*reference*mask).sum(-1)/np.maximum((reference**2*mask).sum(-1),1e-12)

def split_power(p,y,t):
    # prepare admissible prior-day scale factors before accessing target-day observations
    hp=pow_ratio(p.coeff,p.x.hg,p.x.ht)
    hist=multiplier(hp,p.x.hy)
    h1=hist[:,-1]
    h7=hist.mean(1)
    a=np.clip(p.pred*(1+h1[:,None]),0,1)
    b=np.clip(p.pred*(1+h7[:,None]),0,1)
    # Retrospective diagnosis below, every reference path uses measured GHI and T.
    physical=pow_ratio(p.coeff,y.g,y.t)
    morning=(p.env>0)&(np.cumsum(p.env,axis=1)<=p.env.sum(1,keepdims=True)*.5)
    afternoon=(p.env>0)&~morning
    early=multiplier(physical,y.y,morning)
    late=multiplier(physical,y.y,afternoon)
    now=multiplier(physical,y.y)
    def pm(s):
        corrected=physical*(1+np.asarray(s).reshape(-1,1))
        return 100*np.abs((corrected-y.y)*afternoon).mean(1)
    err0=loss(physical,y.y)
    ret=t[KEYS+['phase','ref','pred','Main']].copy()
    return ret.assign(gamma=now,am=early,pm=late,h1=h1,h7=h7,
        full=err0,after_scale=loss(physical*(1+now[:,None]),y.y),
        afternoon=pm(0.),after_am=pm(early),after_h1=pm(h1),after_h7=pm(h7),
        past_1=t.Main-loss(a,y.y),past_7=t.Main-loss(b,y.y),
        known_am=pm(0.)-pm(early),known_shift=err0-loss(physical*(1+now[:,None]),y.y),
        temp_when_g_fixed=loss(pow_ratio(p.coeff,y.g,p.x.ft),y.y)-err0,
        temp_alone=t.Main-loss(pow_ratio(p.coeff,p.ghat,y.t),y.y))

def main():
    rows=[];co=[]
    for cut,train,p,y,t in folds():
        for site,theta in p.model[0].items():
            a,b,c=theta
            co.append(dict(cut=cut,site=site,a=a,b=b,c=c,eta=a+25*b,
                      theta=-b/(a+25*b),equiv_heat=c/b))
        rows.append(split_power(p,y,t))
    frame=save(pd.concat(rows,ignore_index=True),'power_days')
    save(pd.DataFrame(co).drop_duplicates(),'power_parameters')
    records=[]
    for key,u in [('all',frame),('dev',frame[frame.phase=='dev']),('later',frame[frame.phase!='dev']),
             *frame.groupby('site')]:
        records.append(dict(group=key,n=len(u),mean_scale=u.gamma.mean(),sd_scale=u.gamma.std(),
            am_pm=corr(u.am,u.pm),day_1=corr(u.gamma,u.h1),day_7=corr(u.gamma,u.h7),
            **u[['full','after_scale','afternoon','after_am','after_h1','after_h7','past_1','past_7']].mean().to_dict()))
    print(save(records,'power_summary').round(5).to_string(index=False))
    tab=summarize_gain(frame,['past_1','past_7','known_am','known_shift','temp_when_g_fixed','temp_alone'],'power')
    print(tab[tab.group=='all'][['probe','gain','lower','upper','positive_cuts']].round(5).to_string(index=False))

if __name__=='__main__':main()
