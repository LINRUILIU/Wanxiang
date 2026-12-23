"""Verify the standalone candidate before opening any review window."""
from common import *
from candidate_v2 import solution as v2
import mixture
from mixture_tests import forecast
from finalists import MAIN
from experiment import inputs_for,score
from hashlib import sha256
from time import perf_counter
import pickle

def digest(obj):
    return sha256(pickle.dumps(obj,protocol=5)).hexdigest()

def calculate(m,pair):
    h,f=pair
    assert list(f)==KNOWN and len(h)==672 and len(f)==96
    assert h.site.nunique()==1 and h.site.iloc[0]==f.site.iloc[0]
    assert h.time.iloc[-1]+pd.Timedelta(minutes=15)==f.time.iloc[0]
    v=v2.predict(m,h,f)
    assert v.shape==(96,) and np.isfinite(v).all()
    assert np.all((0<=v)&(v<=f.capacity_mw.values)) and (v[f.nwp_ghi.values==0]==0).all()
    return v/f.capacity_mw.values

def verify(train,pairs,check_order=True):
    start=perf_counter()
    before=digest(train)
    m=v2.fit(train)
    assert before==digest(train)
    assert m[1] is not None
    sec_fit=perf_counter()-start
    original=digest(m)
    start=perf_counter()
    reference=[calculate(m,item) for item in pairs]
    sec_pred=perf_counter()-start
    if check_order:
        h,f=pairs[0]
        hh,ff=h.copy(),f.copy()
        for y0,(h,f) in zip(reversed(reference),reversed(pairs)):
            y1=calculate(m,(h.reset_index(drop=True),f.reset_index(drop=True)))
            np.testing.assert_allclose(y1,y0,atol=1e-11,rtol=0)
        h,f=pairs[0]
        pd.testing.assert_frame_equal(h,hh)
        pd.testing.assert_frame_equal(f,ff)
        # Night-only and perturbed NWP days check the deterministic fallback.
        f0=f.assign(nwp_ghi=0.)
        assert not calculate(m,(h,f0)).any()
        f1=f.assign(nwp_temp=f.nwp_temp+np.sin(np.arange(96)))
        test=calculate(m,(h,f1))
        np.testing.assert_allclose(test,convert(m[0],sites(f1),f1.nwp_ghi.values[None],f1.nwp_temp.values[None])[0],atol=1e-12)
    assert digest(m)==original
    return np.stack(reference),sec_fit,sec_pred

def main():
    data=load_data()
    out=[]
    for cut in DEV:
        train=prefix(data,cut)
        cases,x,z=inputs_for(data,cut,'dev')
        pairs=[(h,f) for _,h,f,_ in cases]
        fitted=mixture.fit_variant(train,**MAIN)
        ref=forecast(fitted,x,point='hard')[0]
        actual,tf,tp=verify(train,pairs)
        np.testing.assert_allclose(actual,ref,rtol=0,atol=5e-9)
        out.append(dict(cut=cut,n=len(cases),points=actual.size,max_diff=abs(actual-ref).max(),
                   nmae=score(actual,z.y).mean(),fit_sec=tf,pred_sec=tp))
    result=save(out,'standalone_dev_checks.csv')
    print(result.to_string(index=False))
    print('All standalone, range, fallback, order and model-immutability checks passed.')

if __name__=='__main__':
    main()
