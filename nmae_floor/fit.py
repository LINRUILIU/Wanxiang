"""Recalibrate the existing process families on each expanding prefix, for risk estimation only."""
from pathlib import Path
import os, sys
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
sys.dont_write_bytecode=True
ROOT0=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT0/'cloud_offset'))
from base import (pd,np,N,load_data,prefix,arrays,sky,KEYS,DEV,CHECK,panel,v2,check,
                  read_json,digest,ZipFile,ASSESSED,make_input,pv,STUDENT,NAMES)
import gaussian as gj
import conditional as cond
from rolling_filter import extract, fit_field, get_fields, inverse
from structure import fit_pooled
from concurrent.futures import ProcessPoolExecutor
import argparse
FOLDER=Path(os.environ.get('PV_FLOOR_DIR',Path(__file__).resolve().parent/'results'))
CUTS=DEV+CHECK
FAMILIES=tuple(cond.METHODS)


def frozen_inputs():
    prior=check()
    cloud=ROOT0/'output/cloud_offset.zip'
    assert digest(cloud)==read_json(cloud.with_suffix('.json'))['archive_sha256']
    with ZipFile(cloud) as z:
        for name in z.namelist():
            assert z.read(name)==(ROOT0/name).read_bytes(),name
    prior['cloud_offset']=digest(cloud)
    return prior


def calibration(cut):
    train=load_data(cut)
    assert train.time.dt.dayofyear.max()==cut
    model=v2.fit(train)
    f,ft,g,t,y=arrays(train)
    k=panel.state_train(model,train).argmax(1)
    w=sky.recover(f,ft)
    spec={name:fit_field(*v,k,name) for name,v in get_fields(w,g).items()}
    d=extract(f,ft,g,spec)
    assert d.outside==0
    d.day=np.tile(np.arange(1,cut+1),3)
    init={}
    families={}
    for curve in ['shared','smooth']:
        models=[]
        for j in range(3):
            ix=d.k==j
            result=gj.fit(d.a[ix],d.z[ix],d.mask[ix],spec['actual'][1][j],spec['nwp'][1][j],
                          curve,'general')
            init[j,'all',curve,'general']=result
            models.append((result[0].tolist(),curve,'general'))
        families[curve+'_general']=models
    for offset in ['general','additive']:
        ps=fit_pooled(init,'all',offset=='additive',d=d)
        families['pooled_'+offset]=[(t.tolist(),'shared',offset) for t,_,_ in ps]
    assert set(families)==set(FAMILIES)
    result=dict(cut=cut,actual=list(spec['actual'][0]),nwp=list(spec['nwp'][0]),
                families=families,nuisance=cond.fit_nuisance(train,d.k,spec['actual'][0]))
    print('Calibrated prefix',cut,flush=True)
    return result


def main(jobs):
    FOLDER.mkdir(exist_ok=True,parents=True)
    pv.dump(frozen_inputs(),FOLDER/'sources.json')
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows=list(pool.map(calibration,CUTS))
    pv.dump({str(d['cut']):d for d in rows},FOLDER/'parameters.json')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--jobs',type=int,default=4)
    main(p.parse_args().jobs)
