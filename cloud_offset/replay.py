"""Recompute every result in a distinct directory and compare to the stored run."""
import os, sys, argparse, subprocess, tempfile, time
from pathlib import Path
from hashlib import sha256
import importlib.metadata as metadata
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
STAGES=['structure','forward','scoring','day_memory','uncertainty','equivalence','conditional',
        'filter_check','sensitivity','rolling_filter','recovery','power_level','power_budget']
POOL={'structure','rolling_filter','recovery'}
THREADS=['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS',
         'BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS']


def hashes(folder):
    return {f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(folder.iterdir())
             if f.is_file() and f.suffix in {'.csv','.json'}}


def main(jobs,record):
    if not __debug__:raise RuntimeError('Use a Python interpreter with assertions enabled.')
    env={**os.environ,**{k:'1' for k in THREADS},'PYTHONUTF8':'1','PYTHONDONTWRITEBYTECODE':'1'}
    env.pop('PV_BIAS_DEST',None)
    reference=hashes(HERE/'results')
    assert reference
    files=sorted(HERE.glob('*.py'))
    code={p.name:sha256(p.read_bytes()).hexdigest() for p in files if p.stem in STAGES+['gaussian','base','signals','replay']}
    with tempfile.TemporaryDirectory(prefix='pv_offset_') as tmp:
        env['PV_BIAS_DEST']=tmp
        for s in STAGES:
            start=time.monotonic()
            cmd=[sys.executable,'-B',str(HERE/(s+'.py'))]
            if s in POOL:cmd.extend(['--jobs',str(jobs)])
            print('Running',s,flush=True)
            p=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,encoding='utf-8')
            if p.returncode:
                print(p.stdout,p.stderr)
                p.check_returncode()
            print('Finished',s,round(time.monotonic()-start,2),'seconds',flush=True)
        fresh=hashes(Path(tmp))
        mismatch={n for n in set(reference)|set(fresh) if reference.get(n)!=fresh.get(n)}
        if mismatch:
            for n in sorted(mismatch):
                if n in reference and n in fresh:
                    a,b=((p/n).read_text(encoding='utf-8-sig').splitlines() for p in (HERE/'results',Path(tmp)))
                    for i,(x,y) in enumerate(zip(a,b)):
                        if x!=y:
                            j=next((k for k,(c,d) in enumerate(zip(x,y)) if c!=d),min(len(x),len(y)))
                            print(n,i+1,j+1,x[max(0,j-12):j+24],y[max(0,j-12):j+24])
                            break
            raise ValueError(sorted(mismatch))
        assert reference==hashes(HERE/'results')
    assert code=={n:sha256((HERE/n).read_bytes()).hexdigest() for n in code}
    if record:
        manifest=dict(python=sys.version.split()[0],packages={p:metadata.version(p) for p in
            ['numpy','scipy','pandas','scikit-learn']},stages=STAGES,recomputed_byte_identical=len(fresh),
            sha256_inputs=code,sha256_outputs=fresh)
        (HERE/'replay.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('Independent replay matched',len(fresh),'files byte for byte.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--record',action='store_true')
    args=parser.parse_args()
    main(args.jobs,args.record)
