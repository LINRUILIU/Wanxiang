"""Development-only diagnostics. Free daily fits and controlled tree comparisons."""
from common import *
import sky,analog
from experiment import Experiment
from traditional import tree_predict
from design import train_pairs
from states import fit_daily

def tree_sky(train,x,pairs):
    tr,z=train_pairs(train)
    f,t,*_=arrays(train)
    s=sky.recover(f,t)
    h=analog.fit(train)
    p=h['state']['prob']
    limits=sky.estimate_bounds(s,p)
    past=sky.recover(tr.f,tr.ft)
    test=sky.recover(x.f,x.ft)
    a,b=sky.weather_features(past,limits),sky.weather_features(test,limits)
    for tag,v,w in [('temperature',np.diff(tr.ft,n=2,axis=1).std(1)[:,None],
                                 np.diff(x.ft,n=2,axis=1).std(1)[:,None]),
                    ('cloud_level',a[:,:1],b[:,:1]),
                    ('cloud_sd',a[:,1:],b[:,1:]),('cloud_both',a,b)]:
        yield 'LGB1_'+tag,tree_predict('LightGBM',train,x,1,extra=(v,w))
    for kind in ('XGBoost','HistGBDT','ExtraTrees','LightGBM'):
        yield kind+'_cloud',tree_predict(kind,train,x,7,extra=(a,b))
    yield 'LGB0_cloud',tree_predict('LightGBM',train,x,0,extra=(a,b))
    yield 'LGB1_cloud_power',tree_predict('LightGBM',train,x,1,calibration='direct',extra=(a,b))

def check_sky():
    d=load_data()
    f,ft,g,t,y=arrays(d)
    # The median temperature harmonic gives a robust initial amplitude and phase.
    H=2*np.pi*np.arange(96)/96
    harmonic=(ft[:77]@np.column_stack((np.cos(H),np.sin(H))))/48
    coeff=np.median(harmonic,axis=0)
    print('NWP temperature fitted amplitude and peak slot on first 77 A-days',
          np.linalg.norm(coeff),np.arctan2(coeff[1],coeff[0])%(2*np.pi)*96/(2*np.pi))
    s=sky.recover(f,ft,True)
    w=sky.recover(f,ft)
    z=sky.weather_features(w)
    _,lab=fit_daily(d,'seasonal')
    days=d.time.dt.dayofyear.values[::N]
    sums=pd.DataFrame(dict(day=days,site=sites(d),state=lab,exponent=s['e'],left=s['left'],
                       right=s['right'],noon=s['noon'],length=s['length'],rmse=s['rmse'],
                       fixed_rmse=w['rmse'],mu=s['a'],gain=s['b'],cloud=z[:,0],increment_sd=np.exp(z[:,1])))
    save(sums,'nwp_structure_dev.csv')
    print(sums.groupby('state')[['exponent','fixed_rmse','cloud','increment_sd']].agg(['mean','std']).round(6))
    rows=[]
    for cut in (*DEV,205):
        tr=prefix(d,cut)
        tab=sums[sums.day<=cut]
        ids=tab.index
        params=analog.fit(tr)
        raw=sky.recover(f[ids],ft[ids])
        bounds=sky.estimate_bounds(raw,params['state']['prob'])
        day=days*2*np.pi/365
        X=np.stack([np.ones(len(f)),np.cos(day),np.sin(day)],1)
        beta=np.linalg.lstsq(X[ids],tab.length,rcond=None)[0]
        test=(days>cut)&(days<=cut+32)
        rec=dict(cut=cut,low=bounds[0],high=bounds[1],exponent=tab.exponent.median(),
                center=beta[0],amplitude=np.hypot(*beta[1:]),
                phase_days=np.arctan2(-beta[1],beta[2])*365/(2*np.pi))
        if test.any():
            rec.update(rmse_max=sums[test].fixed_rmse.max(),
                       length_mae=abs(X[test]@beta-sums[test].length).mean())
        rows.append(rec)
    print(save(rows,'nwp_coefficients.csv').round(6).to_string(index=False))

if __name__=='__main__':
    check_sky()
    Experiment('sky_tree').run(tree_sky)
