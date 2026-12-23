"""Verify the locked experiment or rebuild it in a private scratch directory."""
from protocol import *
from freeze import verify, ASSESS, STUDENT, ZIP, RECORD, utcnow
from diagnose import DIAG, independent_check
from risk import LOCATION, signature, SEEDS, SPECS
from evaluate import TRACES, recommendation
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import argparse,subprocess,shutil
import scipy,sklearn,matplotlib

VALIDATION = HERE/'validation.json'


def read_json(filename):
    return json.loads(filename.read_text(encoding='utf-8'))


def validate():
    frozen_model = verify()
    results = read_json(ASSESS/'score_record.json')
    preds = read_json(ASSESS/'forecast_record.json')
    design = read_json(LOCATION/'design.json')
    risk = read_json(LOCATION/'result.json')
    assert frozen_model['frozen_utc'] == preds['frozen_utc']
    assert preds['frozen_utc']<preds['forecasts_utc']<results['scored_utc']<design['started_utc']<risk['finished_utc']
    assert preds['freeze_hash']==digest(RECORD) and preds['traces_sha256']==digest(ASSESS/TRACES)
    assert design['sha256']==signature()
    for folder,source in [(ASSESS,results),(LOCATION,risk)]:
        for name,d in source['sha256'].items():
            assert digest(folder/name)==d,name
    check = read_json(HERE/'course_checks.json')
    assert check['zip_sha256']==digest(ZIP) and check['driver_sha256']==digest(STUDENT/'run.py')
    assert check['default_repeat'] and check['identical_repeats'] and check['model_unchanged']
    assert check['synthetic_cases']==36 and check['synthetic_points']==3456
    t = load('days',ASSESS)
    independent_check(t)
    assert len(t)==675 and t.groupby('stage').size().to_dict()==frozen_model['counts']
    assert not t.duplicated(['site','date']).any()
    assert t.groupby('date').site.nunique().eq(3).all() and t.groupby('cut').size().eq(75).all()
    assert t[t.stage=='new'].date.nunique()==90
    for stage in ['dev','review','new']:
        sub = t[t.stage==stage].sort_values(KEYS)
        pd.testing.assert_frame_equal(sub[KEYS].reset_index(drop=True),schedule(stage)[KEYS].reset_index(drop=True))
    api = load('interface_all',ASSESS)
    assert api.changed_class.sum()==0 and api.order_check.all() and api.unchanged_parameters.all()
    primary,subsets = load('primary',ASSESS),load('sensitivity',ASSESS)
    assert recommendation(primary,subsets)==read_json(ASSESS/'choice.json')
    for name,part in [('dev',t[t.stage=='dev']),('new',t[t.stage=='new']),('review',t[t.stage=='review']),
                      ('all',t),('old',t[t.stage!='new']),('default',t[t.phase=='default']),
                      ('later',t[t.stage!='dev'])]:
        row=primary[primary.group==name].iloc[0]
        assert row.n==len(part)
        for model in ['v2','v3']:
            by_site = part.groupby('site')[model].mean().mean()
            np.testing.assert_allclose(row[model],by_site,rtol=0,atol=1e-9)
            k = (len(part)+19)//20
            np.testing.assert_allclose(row['es95_'+model],part[model].nlargest(k).mean(),atol=1e-9,rtol=0)
        dates=part.groupby('date').gain.mean()
        np.testing.assert_allclose(row.drop_best_day,dates.nsmallest(len(dates)-1).mean(),rtol=0,atol=1e-9)
    d = load('days',LOCATION)
    a = load('events',LOCATION)
    b = load('batches',LOCATION)
    assert set(d.seed)==set(SEEDS) and set(d.scenario)==set(SPECS)
    assert d.groupby(['scenario','seed','site']).size().eq(45).all()
    assert len(d)==len(SEEDS)*len(SPECS)*135
    for key,u in d.groupby('scenario'):
        opposite = u[(u.chosen-u.actual).abs()==2]
        row=a[(a.scenario==key)&(a.group=='opposite')].iloc[0]
        assert len(opposite)==row.n
        np.testing.assert_allclose(row.gain,(opposite.v2-opposite.v3).mean(),rtol=0,atol=1e-9)
        subsets36=u[u.window.isin(range(1,46,4))]
        assert subsets36.groupby('seed').size().eq(36).all()
        np.testing.assert_allclose(subsets36.groupby('seed').gain.mean().values,
                 b[b.scenario==key].sort_values('seed').gain.values,rtol=0,atol=1e-9)
    return dict(v2_verified=True,sealed_sha256=digest(RECORD),zip_sha256=digest(ZIP),predicted_points=675*N,
            synthetic_station_days=len(d),course_mock_points=check['synthetic_points'],
            recommended=read_json(ASSESS/'choice.json')['selected'])


def workspace(base):
    """Use the original v2 lock and referenced inputs. No v3 output tables are copied."""
    def copy(src):
        target=base/src.relative_to(ROOT)
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,target)
    for source in [ROOT/'output/baseline_v2.zip',STUDY/'experiment_v2.zip',ROOT/'output/baseline_v2.json']:
        copy(source)
    with ZipFile(ROOT/'output/baseline_v2.zip') as z:
        assert all(k.startswith('research/') and '..' not in Path(k).parts for k in z.namelist())
        z.extractall(base)
    for k in read_json(STUDY/'freeze.json')['sha256']:
        if not k.startswith('research/'):
            copy(ROOT/k)
    for k in (set(read_json(RECORD)['sha256']) | set(signature())):
        if k.startswith('mechanism/'):
            copy(ROOT/k)
    for src in [*HERE.glob('*.py'),*HERE.glob('0*_*.md'),*DIST.glob('*.py'),DIST/'README.md',
                DIST/'requirements.txt',ZIP,RECORD]:
        copy(src)
    assert not (base/'v3/results').exists()


def replay(jobs):
    verify()
    scratch=ROOT/'tmp'
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='pv3_verify_',dir=scratch) as tmp:
        base=Path(tmp)
        workspace(base)
        env=os.environ.copy()
        env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',PYTHONDONTWRITEBYTECODE='1',
                   MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1')
        def run(script,*args):
            print('Replaying',script,*args,flush=True)
            p = subprocess.run([sys.executable,'-B','-s','v3/'+script+'.py',*args],cwd=base,
                     capture_output=True,text=True,encoding='utf-8',env=env,timeout=1800)
            if p.returncode!=0:
                raise RuntimeError(p.stdout[-700:]+'\n'+p.stderr[-2000:])
        for key in ['protocol','transition','development','increments','power_test']:
            run(key)
        run('scenarios','--jobs',str(jobs))
        run('interface')
        # Same frozen manifest and candidate. This fails if any development output changed.
        run('freeze')
        run('evaluate','--predict')
        run('evaluate','--score')
        run('smoke')
        run('diagnose')
        run('figure')
        run('risk','--jobs',str(jobs))
        reference = {p.relative_to(HERE) for p in OUT.rglob('*') if p.is_file()}
        output = base/'v3'
        assert {p.relative_to(output) for p in (output/'results').rglob('*') if p.is_file()}==reference
        dated = {'forecast_record.json','score_record.json','design.json','result.json'}
        targets = sorted({p for p in reference if p.name not in dated}|{Path('course_checks.json'),Path('v3_compare.png')})
        for p in targets:
            assert (output/p).read_bytes()==(HERE/p).read_bytes(),p
        assert read_json(output/'results/risk/design.json')['sha256']==signature()
        assert read_json(output/'results/assessment/forecast_record.json')['traces_sha256']==digest(ASSESS/TRACES)
        return dict(identical_files=len(targets),excluded_timestamp_records=sorted(dated),
                    identical=[name.as_posix() for name in targets])


def main():
    if not __debug__:
        raise RuntimeError('Run these checks without -O')
    p=argparse.ArgumentParser()
    p.add_argument('--replay',action='store_true')
    p.add_argument('--jobs',type=int,default=4)
    p.add_argument('--record',action='store_true')
    opts=p.parse_args()
    info=validate()
    print(json.dumps(info,indent=2),flush=True)
    if opts.record and not opts.replay:
        raise ValueError('--record requires --replay')
    if opts.replay:
        result=replay(opts.jobs)
        assert info==validate()
        print('Byte-identical non-timestamp outputs:',result['identical_files'])
        if opts.record:
            env=dict(python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,
                     scipy=scipy.__version__,sklearn=sklearn.__version__,matplotlib=matplotlib.__version__)
            with VALIDATION.open('x',encoding='utf-8') as f:
                json.dump(dict(verified_utc=utcnow(),versions=env,**info,**result,
                    sha256={p.relative_to(HERE).as_posix():digest(p) for p in
                            sorted([*HERE.glob('*.py'),*(HERE/f for f in result['identical'])])}),
                          f,ensure_ascii=False,indent=2)
    if VALIDATION.exists():
        for k,d in read_json(VALIDATION)['sha256'].items():
            assert digest(HERE/k)==d,k
        print('Replay record verified.')


if __name__=='__main__':main()
