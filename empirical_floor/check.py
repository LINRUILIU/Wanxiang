"""Replay using only the original student CSV. Cross-check daily minima and matching."""
from pathlib import Path
import tempfile,shutil,sys,subprocess,os,json,hashlib
import pandas as pd
import numpy as np
from matched import CSV,OUT,HERE,read,calendar,reference_only

FILES=['duplicates.json','data_only.csv','data_only_groups.csv','raw_oracle_days.csv','raw_scale_floor.csv']


def clean_replay():
    with tempfile.TemporaryDirectory(prefix='pv_raw_') as folder:
        root=Path(folder)
        code=root/'empirical_floor'
        code.mkdir()
        student=root/'Wanxiang_PV_Student'
        student.mkdir()
        shutil.copyfile(CSV,student/'train.csv')
        for script in ('matched.py','day_oracle.py'):
            shutil.copyfile(HERE/script,code/script)
            subprocess.run([sys.executable,'-I','-B','-c',
                'import sys,runpy;sys.path.insert(0,"empirical_floor");'
                'sys.argv=[sys.argv[1],"--data-only"];runpy.run_path(sys.argv[0],run_name="__main__")',
                str(code/script)],cwd=root,check=True,capture_output=True)
        dest=code/'results'
        assert sorted(p.name for p in dest.iterdir())==sorted(FILES)
        assert all((dest/name).read_bytes()==(OUT/name).read_bytes() for name in FILES)


def verify_median(x,y,ref):
    # Independent L1 solution ignoring clipping. Check the recovered optimum never clips.
    u=np.divide(y,x,out=np.zeros_like(y),where=x>0)
    order=np.argsort(u,axis=1)
    w=np.take_along_axis(x,order,axis=1)
    j=np.argmax(2*w.cumsum(1)>=w.sum(1,keepdims=True),axis=1)
    theta=u[np.arange(len(y)),order[np.arange(len(y)),j]]
    pred=x*theta[:,None]
    assert pred.max()<=1.+1e-10
    np.testing.assert_allclose(100*np.abs(y-pred).mean(1),ref,rtol=0,atol=1.e-8)
    return len(y)


def verify_groups(raw):
    ids=pd.read_csv(OUT/'data_only_groups.csv')
    table=pd.read_csv(OUT/'data_only.csv')
    checked=0
    for row in table.itertuples():
        s=ids[(ids['sample']==row.sample)&(ids.metric==row.metric)]
        t=[]
        for site,g in s.groupby('site'):
            idx=g[['day','near1','near2','near3']].to_numpy()[:,:row.members]-1
            assert np.all(np.diff(np.sort(idx,axis=1),axis=1)>=8)
            for col in idx.T:np.testing.assert_array_equal(np.sort(col),idx[:,0])
            y=np.sort(raw['ABC'.index(site),idx,:,4],axis=1)
            k=row.members//2
            t.extend((y[:,k:]-y[:,:k]).sum(1).mean(1)*100/row.members)
        assert len(t)==row.n and abs(np.mean(t)-row.truth_spread)<1.e-8
        checked+=1
    return checked


def main():
    clean_replay()
    _,a=read()
    data=a[:,7:].reshape(-1,96,5)
    raw=verify_median(data[:,:,0]/1000,data[:,:,4],pd.read_csv(OUT/'raw_oracle_days.csv').scale_floor)
    groups=verify_groups(a)
    p,_=reference_only()
    v=pd.read_csv(OUT/'v2_oracle_days.csv')
    site=np.array(['ABC'.index(s) for s in v.site])
    days=v.day.to_numpy()-1
    y=a[site,days,:,4]
    x=p[site,days]/100
    np.testing.assert_allclose(abs(x-y).mean(1)*100,v.raw,rtol=0,atol=1.e-8)
    v2_days=verify_median(x,y,v.scale_floor)
    info=dict(raw_only_identical=FILES,student_csv_sha256=hashlib.sha256(CSV.read_bytes()).hexdigest(),
          weighted_median_cases_raw=raw,weighted_median_cases_v2=v2_days,independent_group_checks=groups)
    (OUT/'checks.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    print(info)


if __name__=='__main__':main()
