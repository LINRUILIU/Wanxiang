# Visual examples are drawn from the same frozen tables. This runs inside data.py after verification.
hdata=pd.read_csv(R/'Wanxiang/packages/energy-expert/dataset/PVOD/station00.csv',parse_dates=['date_time']).set_index('date_time')
first=hdata.loc[pd.to_datetime(['2019-05-13 05:45:00','2019-05-14 05:45:00'])]
check(first.power,[q['SeasonalNaive'][48],q['y'][48]],5)
check(first.lmd_totalirrad,[963,302])
out['reading']=first[['power','lmd_totalirrad']].values
q['gain']=(wv.SeasonalNaive-wv.AutoRidge).values
q['order']=np.argsort(np.argsort(wv.D.values));q['D']=wv.D.values
profiles=csv('q2/test')
q['compare']=[]
for ix in [7,24]:
    seg=profiles[profiles.origin==wv.origin.iloc[int(np.argsort(wv.D.values)[ix])]]
    assert len(seg)==96
    q['compare'].append(dict(day=str(pd.Timestamp(seg.ds.iloc[48]).strftime('%m.%d')),index=ix,
         prev=seg.prev_ghi.values,fore=seg.forecast_ghi.values,d=seg.D.iloc[0]))
sc2=pd.read_csv(D/'pvod_review/results/windows.csv');sc2=sc2[sc2.phase=='test']
add=['et_matched','et_slot','et_slot_mean1','et_slot_mean2','et_slot_mean7']
q['matched']=sc2[add].mean().values
q['revert']=np.array(sc2.et_slot-sc2.et_slot_mean1)[np.argsort(sc2.D.values)]
check(q['matched'],[.2906,.2536,.2337,.2375,.2412])
assert np.sum(q['revert'][:16]>0)==16 and np.sum(q['revert'][16:]>0)==10
print('q2',[(d['day'],d['d']) for d in q['compare']],q['matched'])
# 3 closest-to-zero daily signals, one per state. Measured-state label never uses forecast volatility.
order=sorted(range(len(m0)),key=lambda n:abs(m0[n]))
daily_names=train.iloc[::96].reset_index(drop=True)
out['twins']=[]
for k in range(3):
    ix=next(s for s in order if lab[s]==k)
    rr=daily_names.iloc[ix]
    out['twins'].append(dict(idx=ix,site=rr.site,day=rr.time.strftime('%m.%d'),z=z[ix],mean=m0[ix],sd=v0[ix]))
print('three days',[(r['site'],r['day'],r['mean'],r['sd']) for r in out['twins']])
# Full-year profile groups used only for the descriptive evidence in the middle section.
s0=out['may'];rr=s0['rest'];ev=s0['env'];fv=s0['f']
ref=np.linalg.lstsq(np.stack([ev,ev*rr],axis=1),fv,rcond=None)[0]
base=ref[0]*ev
ss=ev>.11
gj=(fv[ss]-base[ss])/ev[ss]
s0['irSmooth']=base
s0['detG']=np.where(ss,(fv-base)/np.maximum(ev,.01),0)
s0['detT']=rr
s0['corr']=float(np.corrcoef(rr[ss],gj)[0,1])
s0['signalFit']=ref
s0['Afull']=out['A']
print('daylight agreement',s0['corr'],ref)
s0['u']=s0['prior']*s0['ell']
s0['Apost']=s0['u'].sum()
s0['predHistory']=np.vstack((s0['pi'],s0['filters'][:-1]@s0['A']))
print('class parameters',s0['beta'],'prior',s0['prior'],'post',s0['posterior'])
print('three counterfactuals',s0['irrad'][:,48],s0['power'][:,48],s0['power'][0].max(),s0['actual'].max(),s0['t'][48])
out['siteMetrics']=d.groupby('site')[metrics].mean().values
out['changed']=[dict(site=z.site,day=z.date,full=z.v2_error,control=z.base_error,direction=int(z.state),orig=int(z.alt_state)) for z in post[chg].itertuples()]
out['deltaMap']=(post.v2_error-post.base_error).values
out['share']=[]
for k in range(3):
 rec=p.set_index(['site','date']).join(post.set_index(['site','date'])[['state']])
 rec=rec[rec.state==k];err=((rec.V2-rec.actual_mw)/rec.capacity*100).values.reshape(-1,96)
 net=np.mean(abs(err.mean(1)));tot=abs(err).mean()
 out['share'].append([len(err),net,tot-net,tot])
check(np.array(out['share'])[:,1:], [[1.3177,.4343,1.7521],[2.2334,1.4952,3.7286],[.9382,.1132,1.0515]])
# Representative mixed-sign case near the group median net and cancelling components.
cday=p.set_index(['site','date']).join(post.set_index(['site','date'])[['state']])
cday=cday[cday.state==1]
err=(cday.V2-cday.actual_mw)/cday.capacity*100
net=abs(err.groupby(level=[0,1]).mean()); dif=abs(err).groupby(level=[0,1]).mean()-net
ii=((net-net.median()).abs()+(dif-dif.median()).abs()).idxmin()
out['cloudResidual']=dict(site=ii[0],day=ii[1],e=err.loc[ii].to_numpy(),net=net.loc[ii],offset=dif.loc[ii])
print('cloud day',ii,net.loc[ii],dif.loc[ii])
out['devBySite']=d[d.phase=='dev'].groupby('site')[metrics].mean().values

