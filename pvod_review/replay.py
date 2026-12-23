"""Run both official PVOD baselines and the two added methods in an isolated folder."""
import re
import sys
import json
import tempfile
import hashlib
import subprocess
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OUT=HERE/'results'
sys.path.insert(0,str(ROOT))
import pvod
import numpy as np
import pandas as pd


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scrub(s):
    return re.sub(r' at 0x[a-fA-F0-9]+','',s)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    assert len(sys.argv)==1
    report=dict(python=sys.version.split()[0],station_sha256=sha(pvod.STATION),
          repo_commit=subprocess.check_output(['git','-C',str(ROOT/'Wanxiang'),'rev-parse','HEAD'],text=True).strip(),
          pvod_sha256=sha(ROOT/'pvod.py'),requirements_sha256=sha(ROOT/'requirements.txt'),comparisons={})
    with tempfile.TemporaryDirectory(prefix='pvod_q12_') as tmp:
        # Package and station paths still point to the real read-only repository.
        pvod.ROOT=Path(tmp)
        pvod.Q1=Path(tmp)/'results/q1'
        pvod.Q2=Path(tmp)/'results/q2'
        pvod.main()
        for section,source in [('q1',pvod.Q1),('q2',pvod.Q2)]:
            old=ROOT/'results'/section
            expected={f.name for f in old.glob('*.csv')}
            assert set(f.name for f in source.glob('*.csv'))==expected
            for name in sorted(expected):
                a,b=old/name,source/name
                x,y=pd.read_csv(a),pd.read_csv(b)
                if name=='model_catalog.csv':
                    x=x.map(lambda v:scrub(v) if isinstance(v,str) else v)
                    y=y.map(lambda v:scrub(v) if isinstance(v,str) else v)
                pd.testing.assert_frame_equal(x,y,rtol=1e-11,atol=1e-11)
                nums=x.select_dtypes('number').columns
                dif=np.abs(x[nums]-y[nums]).max().max() if len(nums) else 0.
                report['comparisons'][section+'/'+name]=dict(rows=len(x),same_bytes=sha(a)==sha(b),
                    max_abs_diff=float(dif) if np.isfinite(dif) else None,sha256=sha(a))
            for p in source.glob('*.json'):
                assert json.loads(scrub(p.read_text(encoding='utf-8')))==json.loads(scrub((old/p.name).read_text(encoding='utf-8')))
        trials=re.findall(r'Trial (\d+) finished with value: ([\d.e+-]+|inf)',(pvod.Q1/'run.log').read_text(encoding='utf-8'))
        report['trials']={k:v for k,v in trials}
        report['json_equal_ignoring_memory_addresses']=True
    (OUT/'replay.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print('Verified numeric equality for',len(report['comparisons']),'CSV files.')


if __name__=='__main__':main()
