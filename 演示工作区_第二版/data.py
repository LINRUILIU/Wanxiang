"""Recreate the numerical objects for the lecture using the frozen course pipeline.
No fitting on target days. The two worked predictions use their own training prefixes.
Run with the project's venv. Never mutates a results file.
"""
from pathlib import Path
import sys, hashlib, json
import pandas as pd
import numpy as np
W=Path(__file__).resolve().parent
R=W.parent
D=R/'交付/实验包'
E=D/'results'
F=R/'research/results'
sys.path.insert(0,str(D))
from q3 import solution as v
def check(z,x,prec=4):
    assert np.allclose(z,x,atol=0.50005*10**(-prec),rtol=0),(z,x)
def csv(k): return pd.read_csv(E/(k+'.csv'))
def hsh(f):return hashlib.sha256(f.read_bytes()).hexdigest()
assert hsh(Path(v.__file__))=='8cb3f933c81a267c6c999464577a460c9973fd506e680850fa78fa07024f1d1a'
assert hsh(D/'q3/run.py')==hsh(R/'Wanxiang_PV_Student/run.py')
def pack(df,cols):
    return {col:df[col].values for col in cols}
out={}
# 2019, historical method replay
a=csv('q1/window')
assert a.ds[48]=='2019-05-14 05:45:00' and len(a)==96
weights=json.loads((D/'pvod_review/results/checks.json').read_text(encoding="utf8"))["test"]
ww=weights['previous_weight']
bef=csv('q2/test').query("origin=='2019-05-12 17:30:00'").SeasonalNaive.to_numpy()
assert np.max(abs(ww*a.SeasonalNaive+(1-ww)*bef-a.AutoRidge))<1.e-9
wv=csv('q2/windows')
sc=csv('q2/scenarios')
keys=['SeasonalNaive','AutoRidge','DirectRidge','ExtraTrees']
q=pack(a,['y','AutoRidge','SeasonalNaive'])
q['prev2']=bef
q['wins']=(wv.AutoRidge<wv.SeasonalNaive).astype(int).values
q['scores']=wv[keys].mean().values
q['scenes']=sc.pivot(index='model',columns='scene',values='mae').loc[keys,['low','high']].values
q['groupD']=np.sort(wv.D.values)
q['w']=ww
assert sum(q['wins'])==18
check(q['scores'],[.3727,.3504,.3582,.2910])
check(q['scenes'],[[.2054,.54],[.2337,.4670],[.3048,.4117],[.2261,.3560]])
check([q['y'][48],q['SeasonalNaive'][48]],[1.6805,4.3594])
out['q']=q
c=csv('q2/case')
assert c.ds[43]=='2019-06-07 04:30:00' and c.ds[55]=='2019-06-07 07:30:00'
out['bad']=pack(c,['forecast_ghi','actual_ghi','ExtraTrees','y'])
check((c.ExtraTrees-c.y).values[[43,55]],[-2.5358,2.4309])
print('Q1 day extrema',[(x,float(np.max(q[x]))) for x in ('prev2','y','SeasonalNaive')])
print('Q2 case',c[['actual_ghi','forecast_ghi','ExtraTrees','y']].max().values)
# Development. Compare only on the 300 shared development cases
models=pd.read_csv(F/'development_methods.csv').set_index('method')
chosen=['OriginalRidge','Kalman','SARIMAX96','v1','XGBoost_cloud','TinyConv_cloud_mean','LGB1_cloud_sd','Specialist_HMM','Specialist_residual','Main']
out['bench']=models.loc[chosen,'mean'].values
out['benchRaw']=models.loc[chosen,['d77','d109','d141','d173']].values
order=pd.read_csv(F/'order_extra.csv')
order=order[(order['view']=='measured_temp')&(order.cut.isin([77,109,141,173]))]
out['order']=order[order.model=='HMM'].groupby('k').log_score.mean().values
out['iid']=order[(order.model=='GMM')&(order.k==3)].log_score.mean()
check(out['order'],[-2.637,-1.444,-.773,-.834,-.867,-.898],3)
check(out['iid'],-1.082,3)
print('search',out['bench'],out['order'])
# Recompute forward probabilities, signal, class-specific calibration, and conversion to MW.
train=pd.read_csv(R/'Wanxiang_PV_Student/train.csv',parse_dates=['time']).sort_values(['site','time']).reset_index(drop=True)
d=csv('q3/daily')
p=csv('q3/points')
post=pd.read_csv(R/'报告工作区/posterior_check.csv')
features=lambda g:v._weather(*[g[x].to_numpy().reshape(-1,96) for x in ['lmd_ghi','lmd_temp']])
def model(cut):
    tr=train[train.time<train.time.min()+pd.Timedelta(days=int(cut))].copy()
    m=v.fit(tr)
    co,(st,bd,cent,cov,beta)=m
    o,s,mu,cv,A,pi=st
    e=lambda t:v._likelihood((features(t)-o)/s,mu,cv)
    filt=v._filter(e(tr).reshape(3,-1,3),A,pi)
    return m,co,bd,cent,cov,beta,A,pi,e,filt
def example(date):
    row=post[(post.date==date)&(post.site=='C')].iloc[0]
    m,co,bd,cent,cov,beta,A,pi,e,filt=model(row.cut)
    a=pd.Timestamp(date)
    h=train[(train.site=='C')&(train.time>=a-pd.Timedelta(days=7))&(train.time<a)]
    f=train[(train.site=='C')&(train.time>=a)&(train.time<a+pd.Timedelta(days=1))]
    assert len(h)==672 and len(f)==96 and min(h.time)>=train.time.min()+pd.Timedelta(days=int(row.cut))
    tt,ff=f.nwp_temp.to_numpy(),f.nwp_ghi.to_numpy()
    sig,env,length,rmse=v._cloud(ff[None],tt[None])
    z=v._logit(sig,*bd)[0]
    ell=v._likelihood(v._describe(z[None])[0],cent,cov)
    obs=e(h)
    filt7=v._filter(obs[None],A,pi)[0]
    prior=filt7[-1]@A
    freq=filt.mean((0,1))
    answer=v._norm(ell*prior)
    if date=='2025-05-19':
        keep=train[train.time<train.time.min()+pd.Timedelta(days=int(row.cut))]
        signal0,_,_,_=v._cloud(*[keep[col].to_numpy().reshape(-1,96) for col in ('nwp_ghi','nwp_temp')])
        z0=v._logit(signal0,*bd)
        trXY=np.c_[z0.mean(1),np.diff(z0,axis=1).std(1),filt.reshape(-1,3).argmax(1)]
        assert len(trXY)==327
        out['mapFit']=dict(dot=trXY,center=cent,transform=np.linalg.cholesky(cov))
        print('109d gaussian centers',cent,'ranges',trXY.min(0),trXY.max(0))
    flat=v._norm(ell*freq)
    for name,arr in [('prior',prior),('frequency',freq),('evidence',ell),('filtered',answer),('independent',flat)]:
        check(arr,[row[name+'_'+str(i)] for i in range(3)],9)
    ratio=beta[:,0:1]+beta[:,1:2]*z.mean()+beta[:,2:3]*(z-z.mean())
    irradiance=np.maximum(0,1000*ratio*env[0]*(length[0]/48)**1.2)
    preds=np.stack([np.clip(v._power(g,tt)@co['C'],0,1)*f.capacity_mw.values for g in irradiance])
    tp=p[(p.date==date)&(p.site=='C')]
    assert flat.argmax()==2 and answer.argmax()==0 and len(tp)==96
    check(preds[answer.argmax()],v.predict(m,h,f.iloc[:,:5]),9)
    check(preds[answer.argmax()],tp.V2,8)
    check(preds[flat.argmax()],tp.NoHistory,8)
    check(f.power_mw,tp.actual_mw,8)
    print(date,'ranges',np.round([ff.max(),tt.min(),tt.max(),z.min(),z.max(),z.mean(),np.std(np.diff(z)),irradiance.max(),preds.max()],4))
    print('7days',np.round(filt7,3).tolist(),'A',np.round(A,3).tolist())
    print('prior,likelihood,freqpost,post',*[x.round(4) for x in [prior,ell,flat,answer]])
    print('by day max',h.lmd_ghi.values.reshape(7,96).max(1))
    return dict(date=date,history=h.lmd_ghi.to_numpy().reshape(7,96),temps=h.lmd_temp.to_numpy().reshape(7,96),obs=obs,pi=pi,A=A,filters=filt7,prior=prior,freq=freq,ell=ell,posterior=answer,flat=flat,f=ff,t=tt,tempc=v.TEMP_CYCLE+tt.mean(),rest=tt-v.TEMP_CYCLE-tt.mean(),env=env[0],z=z,mean=z.mean(),sd=np.std(np.diff(z)),irrad=irradiance,power=preds,actual=tp.actual_mw.values,err=[row.base_error,row.v2_error],beta=beta,co=co['C'])
out['may']=example('2025-05-19')
out['sep']=example('2025-09-02')
m,co,bd,cent,cov,beta,A,pi,e,filt=model(365)
signals,_,_,_=v._cloud(*[train[c].to_numpy().reshape(-1,96) for c in ('nwp_ghi','nwp_temp')])
z=v._logit(signals,*bd)
m0=z.mean(1);v0=np.diff(z,axis=1).std(1);lab=filt.reshape(-1,3).argmax(1)
out['dots']=np.c_[m0,v0,lab]
out['A']=A
print('scatter ranges',m0.min(),m0.max(),v0.min(),v0.max())
sel=abs(m0)<.5
assert (np.bincount(lab[sel])==[54,108,30]).all()
print('central median', [np.median(v0[sel&(lab==i)]) for i in range(3)])
# Validation, history ablation and changing labels
metrics=['OriginalRidge','V1','V2','NoVolatility','NoHistory','NoWithinDay']
out['overall']=d[metrics].mean().values
out['rounds']=d.groupby('cut')[metrics].mean().values
out['reserve']=d[d.phase=='reserve'][metrics].mean().values
check(out['overall'],[3.1603,2.6519,2.1981,2.8161,2.2982,2.2972])
check(out['reserve'][:3],[2.8956,2.3981,1.7797])
check(d[d.phase=='dev'].V2.mean(),out['bench'][-1],8)
alt=np.sort(post[['independent_'+str(i) for i in range(3)]].to_numpy(),axis=1)
gap=alt[:,2]-alt[:,1]
chg=(post.state!=post.alt_state).values
sign=chg*np.sign((post.base_error-post.v2_error).values)
idx=np.argsort(gap)
temporal=np.argsort(np.argsort((post.date+' '+post.site).to_numpy()))
assert ((abs(post.state-post.alt_state)==2)&chg).sum()==13
out['decisions']=np.c_[gap[idx],sign[idx],temporal[idx],(post.state-post.alt_state).to_numpy()[idx]]
assert (chg.sum(),chg[idx[:68]].sum(),(sign>0).sum())==(14,12,11)
out['stations']=post.groupby('state').v2_error.mean().values
# All public-day measured power profiles by predicted state, in fraction of site capacity.
idx=post.set_index(['site','date']).state
j=p.copy()
j['f']=j.actual_mw / j.capacity
g=j.groupby(['site','date'],sort=True).f.agg(list)
out['weaves']=[np.array(g.loc[idx[idx==i].index].tolist()).round(4) for i in range(3)]
assert [len(a) for a in out['weaves']]==[222,231,222]
check(post[post.state==1].v2_error.sum()/post.v2_error.sum(),.581,3)
# Synthetic sample paths, retaining the paired seed identity
u=csv('simulation/batches')
u=u[u.site=='mean'] if 'mean' in set(u.site) else u[u.site.isin(list('ABC'))]
out['sim']=np.stack([u[u.calendar==c].groupby('seed')[metrics[:3]].mean().values for c in ('first96','monthly')])
assert out['sim'].shape==(2,64,3)
assert (out['sim'][:,:,2]<out['sim'][:,:,0]).sum()==127
w=csv('simulation/weather')
out['w']=np.stack([w[w.calendar==c].set_index('weather').loc[['阴雨','多云','晴天'],'V2'].values for c in ['first96','monthly']])
check(out['w'][1],[1.6841,3.4834,1.0126])
print('public by state',out['stations'],'sim',out['sim'].mean(1).round(5))
exec(compile((W/'evidence.py').read_text('utf8'),'evidence.py','exec'))
def convert(o):
    if isinstance(o,dict):return {k:convert(a) for k,a in o.items()}
    if isinstance(o,(list,tuple)):return [convert(a) for a in o]
    if isinstance(o,np.ndarray):return convert(o.tolist())
    if isinstance(o,(np.int64,np.int32)):return int(o)
    if isinstance(o,(float,np.float64,np.float32)):return round(float(o),7)
    return o
(W/'src/data.json').write_text(json.dumps(convert(out),separators=(',',':'),ensure_ascii=False,allow_nan=False),encoding='utf8')
