"""Fixed low-dimensional probes of v2's remaining irradiance error.

The response functions take a frozen training prefix and a Path made exclusively
from legal inputs. Only the evaluation function sees the current day's truth.
"""
from panel import *
from paired import summarize_gain

def history_features(p):
    # Daily residuals from measured history are available. Use only the day's
    # own forecast for its old predicted mean, with no unavailable 8th day.
    x=p.x
    s,h=x.hf.shape[:2]
    g=x.hg.reshape(-1,N)
    f=x.hf.reshape(-1,N)
    temp=x.hft.reshape(-1,N)
    sig,e,length,_=v2._cloud(f,temp)
    z=v2._logit(sig,*p.model[1][1])
    features=v2._describe(z)
    _,_,means,cov,betas=p.model[1]
    state=posterior(loggauss(features,means,cov),p.mass).argmax(1)
    b=betas[state]
    sun=1000*e*(length[:,None]/48)**1.2
    expected=np.maximum(0,b[:,:1]+b[:,1:2]*features[:,:1]+b[:,2:3]*(z-features[:,:1]))
    def energy(q):return (q.sum(1)/sun.sum(1)).reshape(s,h)
    physical=pow_ratio(p.coeff,x.hg,x.ht)
    equipment=(x.hy-physical).sum(2)/np.maximum(.01,physical.sum(2))
    return dict(corrected=energy(g-sun*expected),raw=energy(g-f),equipment=equipment)

def covariates(p,trend=None):
    z=p.z
    m=p.model[1][2][p.pick]
    level=z.mean(1)
    a=level-m[:,0]
    fluct=z-level[:,None]
    x=p.x
    lum=(p.length/48)**1.2
    temp=(x.ft-v2.TEMP_CYCLE-p.proxy).mean(1)
    amp=x.f.sum(1)/(p.env*p.proxy).sum(1)/lum
    seasonal=np.column_stack([np.ones(p.n),p.length-48,x.s=='B',x.s=='C',p.pick==1,p.pick==2])
    if trend is None:trend=np.linalg.lstsq(seasonal,temp,rcond=None)[0]
    bg=temp-seasonal@trend
    prev=history_features(p)
    symmetric=.5*(np.roll(z,4,axis=1)+np.roll(z,-4,axis=1))-z
    tilt=.5*(np.roll(z,-4,axis=1)-np.roll(z,4,axis=1))
    def full(y):
        return np.broadcast_to(y[:,None],z.shape)
    features=dict(
       intercept=[],
       level=[full(a)],
       level_curve=[full(a*a)],
       endpoint=[full(z[:,0]+z[:,-1]-2*level)],
       intensity=[full(bg),full(amp)],
       geography=[full(p.length),full(x.s=='B'),full(x.s=='C')],
       roughness=[full(v2._describe(z)[:,1]-m[:,1])],
       history1=[full(prev['corrected'][:,-1]),full(prev['raw'][:,-1])],
       history7=[full(prev['corrected'].mean(1)),full(prev['raw'].mean(1))],
       linear_shape=[fluct],
       symmetric=[symmetric],
       lead_lag=[tilt],
       nonlinear=[fluct**2,full(a)*fluct])
    return features,trend,prev

def fit_residual(xtrain,r,w,xval):
    # Common scale for all probes. One fixed regularization rather than a search.
    # Training loss approximates solar-weighted absolute error in irradiance.
    n=w.sum()
    cols=[np.ones(len(r))]
    valid=[np.ones(xval[0].shape)] if xval else None
    if len(xtrain):
        for x,X in zip(xtrain,xval):
            mu=x@w/n
            sd=max(np.sqrt((x-mu)**2@w/n),1e-6)
            cols.append((x-mu)/sd)
            valid.append((X-mu)/sd)
    M=np.stack(cols,axis=1)
    theta=np.zeros(len(cols))
    penalty=np.diag([0.]+[.30*n]*(len(cols)-1))
    for _ in range(28):
        v=w/np.sqrt((r-M@theta)**2+.004**2)
        step=np.linalg.solve(M.T@(M*v[:,None])+penalty,M.T@(v*r))
        if np.max(abs(step-theta))<1e-7:
            theta=step
            break
        theta=step
    if xval:return np.einsum('kij,k->ij',np.stack(valid),theta),theta
    return theta[0],theta

def fit_probes(train,p):
    x,obs=train_pairs(train)
    tr=forecast(p.model,x,p.mass)
    controls,coef,_=covariates(tr)
    test,_,prev=covariates(p,coef)
    corrections={name:np.zeros_like(p.z) for name in controls}
    slopes=[]
    for j in range(3):
        sel=(tr.pick==j)[:,None]&(tr.env>.09)
        w=tr.B[sel]/1000
        r=(obs.g[sel]-tr.ghat[sel])/tr.B[sel]
        val=p.pick==j
        for name,c in controls.items():
            delta,theta=fit_residual([u[sel] for u in c],r,w,[u[val] for u in test[name]])
            corrections[name][val]=delta
            slopes.append(dict(state=j,probe=name,n=(tr.pick==j).sum(),
                  **{'coef_'+str(i):v for i,v in enumerate(theta)}))
    return {name:np.maximum(0,p.ghat+p.B*dz) for name,dz in corrections.items()},slopes,prev

def evaluate(p,y,t,paths,prev):
    # Diagnostics: the scoring-day residuals below do not feed the probe fits.
    a=t[KEYS+['phase','ref','pred','Main']].copy()
    den=p.B.sum(1)
    r=y.g-p.ghat
    a['daily_residual']=r.sum(1)/den
    a['daily_power_error']=(y.y-p.pred).mean(1)*100
    a['old_1']=prev['corrected'][:,-1]
    a['old_7']=prev['corrected'].mean(1)
    a['equipment_1']=prev['equipment'][:,-1]
    a['equipment_7']=prev['equipment'].mean(1)
    physical=pow_ratio(p.coeff,y.g,y.t)
    a['equipment_error']=(y.y-physical).sum(1)/physical.sum(1)
    a['base_ghi']=np.abs(r).mean(1)
    diagnostic=[]
    h=p.env>.09
    rr=r/np.maximum(p.B,1)
    rr-=weighted_mean(rr,h)[:,None]
    f=p.z-p.z.mean(1,keepdims=True)
    # Compare association of the actual residual with itself, and with available
    # forecast anomalies. Require the same sunlit slots at all compared lags.
    for lag in (1,4,8):
        m=h[:,lag:]&h[:,:-lag]
        for name,u in [('own',rr),('forecast',f)]:
            for offset in ([-lag] if name=='own' else [-lag,0,lag]):
                key=m.copy()
                if offset<0:early=rr[:,lag:];late=u[:,:-lag]
                elif offset>0:early=rr[:,:-lag];late=u[:,lag:]
                else:early=rr[:,lag:];late=u[:,lag:]
                for j in range(3):
                    mask=key&(p.pick==j)[:,None]
                    x=early[mask];z=late[mask]
                    diagnostic.append(dict(cut=t.cut.iloc[0],phase=t.phase.iloc[0],state=j,source=name,
                        lag=lag,offset=offset,n=len(x),sx=x.sum(),sy=z.sum(),sxy=x@z,sxx=x@x,syy=z@z))
    b=[]
    for name,g in paths.items():
        hat=pow_ratio(p.coeff,g,p.x.ft)
        e=loss(hat,y.y)
        a[name]=t.Main-e
        b.append(a[KEYS].assign(probe=name,power_gain=t.Main-e,ghi_gain=a.base_ghi-abs(g-y.g).mean(1),
             delta_g=(g-p.ghat).sum(1)/den,actual_g=a.daily_residual))
    return a,b,diagnostic

def main():
    frames=[];rows=[];details=[];moments=[]
    for cut,train,p,y,t in folds():
        paths,slopes,prev=fit_probes(train,p)
        a,b,d=evaluate(p,y,t,paths,prev)
        frames.append(a)
        details.extend(b)
        rows.extend([dict(cut=cut,**row) for row in slopes])
        moments.extend(d)
    save(pd.DataFrame(rows).drop_duplicates(),'residual_coefficients')
    save(pd.concat(details,ignore_index=True),'residual_shifts')
    data=pd.concat(frames,ignore_index=True)
    refs=read('observed_states')[['site','date','process_ref']]
    data=data.merge(refs,on=['site','date'],validate='1:1')
    save(data,'residual_days')
    cov=pd.DataFrame(moments)
    cov['period']=np.where(cov.phase=='dev','dev','later')
    cov=cov.groupby(['period','state','source','lag','offset'])[['n','sx','sy','sxy','sxx','syy']].sum().reset_index()
    cov['corr']=(cov.n*cov.sxy-cov.sx*cov.sy)/np.sqrt((cov.n*cov.sxx-cov.sx**2)*(cov.n*cov.syy-cov.sy**2))
    save(cov,'residual_time')
    cond=[('state_'+str(k),data.process_ref==k) for k in range(3)]
    cond+=[('mixed_dev',(data.process_ref==1)&(data.phase=='dev')),
           ('mixed_later',(data.process_ref==1)&(data.phase!='dev')),
           ('matched',data.pred==data.process_ref)]
    table=summarize_gain(data,list(paths),'residual',cond)
    prev=[]
    for key,ix in [('all',np.ones(len(data),bool)),('dev',data.phase=='dev'),('later',data.phase!='dev')]+cond:
        t=data[ix]
        prev.append(dict(group=key,n=len(t),history_1=corr(t.old_1,t.daily_residual),
            history_7=corr(t.old_7,t.daily_residual),equip_1=corr(t.equipment_1,t.equipment_error),
            equip_7=corr(t.equipment_7,t.equipment_error)))
    print(save(prev,'residual_history').round(4).to_string(index=False))
    print(table.pivot(index='probe',columns='group',values='gain').round(5).to_string())
    print(table[table.group=='all'][['probe','lower','upper','positive_cuts']].round(5).to_string(index=False))

if __name__=='__main__':main()
