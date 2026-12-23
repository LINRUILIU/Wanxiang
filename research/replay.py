"""Repeat the frozen investigation in an isolated local directory, leaving results untouched."""
from pathlib import Path
import os,sys,shutil,json,tempfile,subprocess,argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from time import perf_counter
from common import HERE,STUDENT,OUT,np,pd

def run_all(full=False,jobs=2):
    root=(HERE.parent/'tmp').resolve()
    root.mkdir(exist_ok=True)
    start=perf_counter()
    with tempfile.TemporaryDirectory(prefix='v2_replay_',dir=root) as scratch:
        dest=Path(scratch).resolve()
        assert dest.parent==root and dest.name.startswith('v2_replay_')
        study=dest/'research'
        study.mkdir()
        student=dest/STUDENT.name
        student.mkdir()
        for name in ('train.csv','solution.py','original_ridge.py','run.py'):
            shutil.copy2(STUDENT/name,student/name)
        (dest/'output').mkdir()
        shutil.copy2(HERE.parent/'output/baseline_v1.zip',dest/'output/baseline_v1.zip')
        for fn in [*HERE.glob('*.py'),HERE/'freeze.json']:
            shutil.copy2(fn,study/fn.name)
        shutil.copytree(HERE/'candidate_v2',study/'candidate_v2',ignore=shutil.ignore_patterns('__pycache__'))
        env=os.environ.copy()
        env.update(PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',
                   PYTHONPATH=os.pathsep.join([str(HERE/'.deps'),str(HERE/'.dl')]))
        def run(task):
            cmd=[sys.executable,'-B','-u',*task.split(' ')]
            proc=subprocess.run(cmd,cwd=study,env=env,capture_output=True,encoding='utf8',errors='replace')
            if proc.returncode:
                raise RuntimeError(f'{task} failed\n{proc.stdout[-700:]}\n{proc.stderr[-2200:]}')
            print('Passed',task,'| elapsed',round(perf_counter()-start,1),'s',flush=True)
        def chain(tasks):
            for task in tasks:run(task)
        run('review.py check')
        if full:
            # Tasks in each list are ordered. Different lists have disjoint outputs.
            branches=[
                ['states.py','order_checks.py'],
                ['experiment.py','traditional.py','hmm_tests.py','mixture_tests.py','analog_tests.py',
                 'refine.py','sky_tests.py','finalists.py'],
                ['neural.py','neural.py --cloud','simulate.py','structured.py','augment.py','coupled_tests.py'],
                ['year_states.py','structured.py --days 365','precheck.py']]
            with ThreadPoolExecutor(max_workers=max(1,min(jobs,4))) as pool:
                list(pool.map(chain,branches))
            run('review.py both')
            run('summarize.py')
            run('series.py')
            run('smoke.py')
            wanted=['development_cases','order','order_extra','year_order','review_v1','review_reserve',
                    'nwp_coefficients','paired_cases','primary','scoreboard','coupled_365','coupled_205',
                    'year_transitions','forecast_diagnostic_dev','points_v1','points_reserve','points_dev']
        else:
            run('precheck.py')
            (study/'results').mkdir(exist_ok=True)
            shutil.copyfile(OUT/'review_v1.csv',study/'results'/'review_v1.csv')
            target=study/'synthetic'/'coupled365'
            target.mkdir(parents=True)
            shutil.copyfile(HERE/'synthetic/coupled365/markov_817.csv.gz',target/'markov_817.csv.gz')
            run('smoke.py')
            wanted=[]
        checks={}
        for name in [*wanted,'standalone_dev_checks']:
            a,b=[pd.read_csv(folder/(name+'.csv')) for folder in (OUT,study/'results')]
            if name=='standalone_dev_checks':
                a=a.drop(columns=['fit_sec','pred_sec'])
                b=b.drop(columns=['fit_sec','pred_sec'])
            pd.testing.assert_frame_equal(a,b,atol=1.e-7,rtol=1.e-9)
            checks[name]=len(b)
        other=json.loads((study/'results'/'course_checks.json').read_text(encoding='utf-8'))
        ref=json.loads((OUT/'course_checks.json').read_text(encoding='utf-8'))
        for k in ('driver','fixed_run_sha256','default_repeat','synthetic_cases','synthetic_rows',
                  'cases_repeat','prediction_sha256'):
            assert other[k]==ref[k],k
        count=0
        if full:
            for f in (HERE/'synthetic').rglob('*.csv.gz'):
                test=study/f.relative_to(HERE)
                pd.testing.assert_frame_equal(pd.read_csv(f),pd.read_csv(test),atol=1e-7,rtol=1.e-9)
                count+=1
        record=dict(full=full,comparison_rows=checks,synthetic_files=count,course=other['driver'],
                    solution_sha256=sha256((study/'candidate_v2/solution.py').read_bytes()).hexdigest(),
                    seconds=round(perf_counter()-start,1))
        key='replay_all.json' if full else 'replay_quick.json'
        (OUT/key).write_text(json.dumps(record,indent=2),encoding='utf-8')
        print('Replay and numerical checks passed.',record)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--all',action='store_true')
    p.add_argument('--jobs',type=int,default=2)
    args=p.parse_args()
    run_all(args.all,args.jobs)
