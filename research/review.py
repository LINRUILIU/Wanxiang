"""Pre-specified evaluation, run only on frozen source code. No post-review selection."""
from common import *
from experiment import inputs_for,offline,score
from precheck import verify
from finalists import MAIN,CONTROL,corrected_tree
from mixture_tests import forecast
from traditional import tree_predict,lag96,daily_predict
from coupled_tests import extra
from design import train_pairs
from structured import Coupled,SIM_SEEDS
import original_ridge
import solution as v1
import analog,mixture,sky
from hashlib import sha256
import json
import datetime
from time import perf_counter

LOCK=HERE/'freeze.json'
SOURCES=['common.py','analog.py','sky.py','mixture.py','design.py','experiment.py',
         'traditional.py','time_models.py','states.py','simulate.py','structured.py',
         'coupled_tests.py','mixture_tests.py','finalists.py','precheck.py','review.py',
         'candidate_v2/solution.py','candidate_v2/run.py','candidate_v2/requirements.txt']
REFERENCES=['Yesterday','OriginalRidge','v1','SARIMAX96','Kalman','LightGBM_h1',
            'LGB1_cloud_sd','CloudTree_markov_mix','Specialist_HMM','Specialist_residual']
ABLAT=['MixtureMedian','NoHistory','YesterdayState','NoVolatility','NoWithinDay','NoDailyLevel','Main_K4']
METHODS=['Main',*REFERENCES,*ABLAT]

def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()

def signatures():
    paths=[HERE/name for name in SOURCES]+[STUDENT/f for f in ('train.csv','solution.py','run.py','original_ridge.py')]
    paths.append(HERE.parent/'output/baseline_v1.zip')
    return {p.relative_to(HERE.parent).as_posix():file_digest(p) for p in paths}

def freeze():
    assert not LOCK.exists(), 'The original freeze is immutable'
    assert file_digest(STUDENT/'run.py')==file_digest(HERE/'candidate_v2/run.py')
    c=pd.read_csv(OUT/'standalone_dev_checks.csv')
    assert c.points.sum()==28800 and c.max_diff.max()<5e-9
    meta=dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        primary='Main',algorithm='3-state measured GHI + temperature HMM, learned NWP proxy limits, '
        '7-day forward filtering, hard MAP choice, smoothed LAD per state, per-site physical response',
        baseline='v1',references=REFERENCES,controls=ABLAT,train_days=CHECK,
        offsets={k:list(offsets(k)) for k in ('v1','reserve')},
        split='v1 extra 48; v1 default 12; reserved 45. Report separately. No selection on these.',
        statistic='mean station nMAE in %, Main minus v1 in percentage points',
        bootstrap='10k paired resamples, seed 20261222. Dev: circular blocks of 7 forecast dates per fold. '
                  'Review: whole training-prefix clusters. Default only: resample four dates. Keep sites together.',
        dev_nmae=c.nmae.mean(),dev_max_abs_diff=c.max_diff.max(),sha256=signatures())
    with LOCK.open('x',encoding='utf-8') as fp:json.dump(meta,fp,indent=2)
    print(meta['frozen_utc'],meta['primary'],meta['dev_nmae'])

def check():
    m=json.loads(LOCK.read_text(encoding='utf-8'))
    sig=signatures()
    assert m['sha256']==sig, [k for k,v in sig.items() if m['sha256'].get(k)!=v]
    assert m['references']==REFERENCES and m['controls']==ABLAT and m['primary']=='Main'

def predictions(train,x,pairs):
    yield 'Yesterday',x.hy[:,-1]
    yield 'OriginalRidge',offline(original_ridge,train,pairs)
    yield 'v1',offline(v1,train,pairs)
    yield 'SARIMAX96',lag96(train,x)
    yield 'Kalman',daily_predict(train,x,'kalman')
    yield 'LightGBM_h1',tree_predict('LightGBM',train,x,1)
    sim=Coupled(train)
    limits=sky.estimate_bounds(sim.w,analog.fit(train)['state']['prob'])
    aug_features=extra(train_pairs(train)[0],limits),extra(x,limits)
    yield 'LGB1_cloud_sd',tree_predict('LightGBM',train,x,1,extra=aug_features)
    mix=[]
    for seed in SIM_SEEDS:
        synthetic,_=sim.generate(seed,'markov')
        mix.append((1/6,synthetic,extra(train_pairs(synthetic)[0],limits)))
    yield 'CloudTree_markov_mix',tree_predict('LightGBM',train,x,1,extra=aug_features,augment=mix)
    for key,pred in corrected_tree(train,x):
        if key in REFERENCES:yield key,pred
    m=mixture.fit_variant(train,**MAIN)
    for key in ABLAT:
        if key=='Main_K4':
            yield key,forecast(mixture.fit_variant(train,nstates=4,**MAIN),x,point='hard')[0]
        else:yield key,forecast(m,x,**CONTROL[key])[0]

def evaluate(group):
    check()
    assert group in ('v1','reserve')
    data=load_data(365)
    rows,diagnostic,times=[],[],[]
    archive=[]
    for cut in CHECK:
        train=prefix(data,cut)
        cases,x,z=inputs_for(data,cut,group)
        pairs=[(h,f) for _,h,f,_ in cases]
        section='reserve' if group=='reserve' else ('default' if cut==333 else 'extra')
        candidate,train_s,pred_s=verify(train,pairs,True)
        assert np.isfinite(candidate).all()
        times.append(dict(cut=cut,method='Main',seconds=train_s+pred_s,fit_s=train_s,predict_s=pred_s))
        ref=mixture.fit_variant(train,**MAIN)
        compare,p=forecast(ref,x,point='hard')
        np.testing.assert_allclose(candidate,compare,rtol=0,atol=5e-9)
        w=sky.recover(x.f,x.ft)
        inputs=sky.weather_features(w,ref['bounds'])
        # Only the scorer reads held-day weather. It computes a proxy for error stratification.
        st=ref['state']
        for i,(key,*_) in enumerate(cases):
            obs=mixture.observations(np.vstack([x.hg[i],z.g[i]]),np.vstack([x.ht[i],z.t[i]]),ref['obs'])
            e=analog.density((obs-st['center'])/st['spread'],st['mu'],st['cov'])
            inferred=analog.forward(e[None],st['A'],st['pi'])[0,-1].argmax()
            diagnostic.append(dict(phase=section,cut=cut,site=key[1],date=key[2],ref=inferred,
                      pred=p[i].argmax(),correct=int(p[i].argmax()==inferred),confidence=p[i].max(),
                      feature_level=inputs[i,0],increment_std=np.exp(inputs[i,1]),nwp_rmse=w['rmse'][i]))
        out={'Main':candidate}
        start=perf_counter()
        for key,pred in predictions(train,x,pairs):
            times.append(dict(cut=cut,method=key,seconds=perf_counter()-start))
            out[key]=pred
            start=perf_counter()
        assert sorted(out)==sorted(METHODS)
        for key,pred in out.items():
            loss=score(pred,z.y)
            for (ids,*_),err in zip(cases,loss):
                rows.append(dict(phase=section,cut=cut,site=ids[1],date=ids[2],method=key,nmae=err))
        for i,((_,s,date),h,f,actual) in enumerate(cases):
            cap=f.capacity_mw.to_numpy()
            archive.append(pd.DataFrame(dict(phase=section,cut=cut,site=s,date=date,time=f.time.values,
                           capacity=cap,observed=actual.power_mw.to_numpy(),v1=out['v1'][i]*cap,
                           candidate=candidate[i]*cap)))
        print(group,cut,'complete',flush=True)
    table=pd.DataFrame(rows)
    if group=='v1':
        from zipfile import ZipFile
        with ZipFile(HERE.parent/'output/baseline_v1.zip') as zf,zf.open('results/q3/cases.csv') as fp:
            base=pd.read_csv(fp).rename(columns=dict(train_days='cut',Proposed='v1',SeasonalNaive='Yesterday'))
        a=table.pivot(index=['cut','site','date'],columns='method',values='nmae')
        assert len(a)==60
        for col in ['OriginalRidge','v1','Yesterday']:
            ref=base.set_index(['cut','site','date']).loc[a.index,col]
            np.testing.assert_allclose(ref.values,a[col].values,atol=5e-10,rtol=0)
    else:
        assert len(diagnostic)==45
    save(table,'review_'+group+'.csv')
    save(diagnostic,'diagnostic_'+group+'.csv')
    save(times,'review_'+group+'_time.csv')
    save(pd.concat(archive,ignore_index=True),'points_'+group+'.csv')
    print(table.pivot_table(index='method',columns='phase',values='nmae').round(5).to_string())

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['freeze','check','v1','reserve','both'])
    a=p.parse_args().action
    if a=='freeze':freeze()
    elif a=='check':check();print('Frozen hashes match.')
    elif a=='both':
        evaluate('v1')
        evaluate('reserve')
    else:evaluate(a)
