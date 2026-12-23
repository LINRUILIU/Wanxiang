"""Run only the independent mechanism checks. Never update the v2 freeze."""
from pathlib import Path
import importlib,contextlib,io,tempfile,time,json,sys,argparse
import lock

STEPS=('process','evidence','observed','budget','bridge','memory','joint','gates','power',
       'residuals','stability','decision','stress','traces')
HERE=Path(__file__).resolve().parent

def compare(old,new):
    from panel import pd
    src=sorted(f.name for f in old.iterdir() if f.suffix in {'.csv','.json'})
    dst=sorted(f.name for f in new.iterdir() if f.suffix in {'.csv','.json'})
    assert src==dst,(set(src)-set(dst),set(dst)-set(src))
    exact=0
    for name in dst:
        a=old/name
        b=new/name
        if a.read_bytes()==b.read_bytes():
            exact+=1;continue
        if a.suffix=='.json':
            assert json.loads(a.read_text(encoding='utf8'))==json.loads(b.read_text(encoding='utf8'))
        else:
            pd.testing.assert_frame_equal(pd.read_csv(a),pd.read_csv(b),atol=5e-7,rtol=5e-6,obj=name)
    return dict(result_files=len(src),identical_files=exact,tolerance_checks=len(dst)-exact)

def compute(where):
    import panel
    panel.OUT=where
    start=time.perf_counter()
    for step in STEPS:
        print('Starting',step,flush=True)
        m=importlib.import_module(step)
        with contextlib.redirect_stdout(io.StringIO()):
            m.main()
    import verify
    panel.save(verify.pending(),'next_windows')
    result=verify.verify()
    result.update(elapsed_seconds=round(time.perf_counter()-start,2))
    return result

def main():
    if not __debug__:raise RuntimeError('Run without -O')
    arg=argparse.ArgumentParser()
    actions=arg.add_mutually_exclusive_group()
    actions.add_argument('--replay',action='store_true',help='compute in an isolated folder and compare all outputs')
    actions.add_argument('--build',action='store_true',help='refresh only the separate mechanism/results folder')
    opts=arg.parse_args()
    lock.verify()
    import panel
    base=panel.OUT
    if opts.replay:
        with tempfile.TemporaryDirectory(dir=HERE,prefix='recheck_') as folder:
            output=Path(folder)
            result=compute(output)
            result.update(compare(base,output))
            panel.OUT=base
        import scipy,sklearn
        result.update(python=sys.version.split()[0],numpy=panel.np.__version__,pandas=panel.pd.__version__,
               scipy=scipy.__version__,sklearn=sklearn.__version__,stages=list(STEPS))
        result['source_sha256']={p.name:lock.digest(p) for p in sorted(HERE.glob('*.py'))}
        (HERE/'validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    elif opts.build:
        result=compute(base)
    else:
        from verify import verify
        result=verify()
    print(json.dumps({k:v for k,v in result.items() if not k.endswith('sha256')},indent=2))

if __name__=='__main__':main()
