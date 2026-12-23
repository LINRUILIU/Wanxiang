"""Course interface smoke test, with no test-time access to labels or research code."""
from common import *
from review import check,file_digest
from candidate_v2 import solution as v2
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
import shutil,subprocess,re,json

DIST=HERE/'candidate_v2'
MOCK=HERE/'synthetic'/'mock_2026'
ARCHIVE=HERE/'candidate_v2.zip'

def create_mock():
    """36 non-overlapping 8-day samples on a shifted 2026 calendar; interface tests only."""
    source=pd.read_csv(HERE/'synthetic/coupled365/markov_817.csv.gz',parse_dates=['time'])
    h,f,t=[],[],[]
    for site,d in source.groupby('site'):
        for i in range(12):
            seg=d.iloc[N*8*i:N*8*(i+1)].copy()
            seg['time']+=pd.Timedelta(days=365)
            seg.insert(0,'case_id',f'{site}{i+1:02d}')
            h.append(seg.iloc[:-N])
            f.append(seg[['case_id',*KNOWN]].iloc[-N:])
            t.append(seg[['case_id','time','power_mw']].iloc[-N:])
    MOCK.mkdir(exist_ok=True,parents=True)
    for data,name in [(h,'history'),(f,'forecast'),(t,'synthetic_truth')]:
        pd.concat(data,ignore_index=True).to_csv(MOCK/(name+'.csv'),index=False)
    assert len(pd.concat(h))==36*672 and len(pd.concat(f))==36*96
    assert pd.concat(f).groupby('site').size().eq(12*96).all()

def driver(where,*args):
    # -E / -s keeps external user import paths out. The only local Python files
    # in the evaluation folder are the fixed course driver and solution.
    r=subprocess.run([sys.executable,'-E','-s','-B','run.py',*args],cwd=where,
                     capture_output=True,text=True,check=True,timeout=120)
    return r.stdout.strip()

def smoke():
    check()
    create_mock()
    with ZipFile(ARCHIVE,'w',compression=ZIP_DEFLATED) as z:
        for filename in ['solution.py','run.py','requirements.txt','README.md']:
            z.write(DIST/filename,filename)
    root=(HERE.parent/'tmp').resolve()
    root.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='course_v2_',dir=root) as tmp:
        temp=Path(tmp).resolve()
        assert temp.parent==root
        with ZipFile(ARCHIVE) as z:z.extractall(temp)
        assert file_digest(temp/'run.py')==file_digest(STUDENT/'run.py')
        shutil.copyfile(STUDENT/'train.csv',temp/'train.csv')
        default=driver(temp)
        again=driver(temp)
        assert again==default
        expected=pd.read_csv(OUT/'review_v1.csv').query('phase=="default" and method=="Main"').nmae.mean()
        result=float(re.search(r'solution validation nMAE = ([\d.]+)%',default).group(1))
        assert abs(expected-result)<.000051
        folder=temp/'cases'
        folder.mkdir()
        for kind in ('forecast','history'):
            shutil.copyfile(MOCK/f'{kind}.csv',folder/f'{kind}.csv')
        driver(temp,'cases','prediction.csv')
        driver(temp,'cases','repeat.csv')
        assert file_digest(temp/'prediction.csv')==file_digest(temp/'repeat.csv')
        h=pd.read_csv(folder/'history.csv',parse_dates=['time'])
        f=pd.read_csv(folder/'forecast.csv',parse_dates=['time'])
        y=pd.read_csv(temp/'prediction.csv',parse_dates=['time'])
        assert y[['case_id','time']].equals(f[['case_id','time']])
        assert y.shape==(3456,3) and y.prediction_mw.between(0,f.capacity_mw).all()
        model=v2.fit(load_data(365))
        for cid,rows in f.groupby('case_id'):
            p=v2.predict(model,h[h.case_id==cid].drop(columns='case_id'),rows.drop(columns='case_id'))
            np.testing.assert_allclose(y.loc[y.case_id==cid,'prediction_mw'],p,rtol=0,atol=1e-10)
        shutil.copyfile(temp/'prediction.csv',MOCK/'prediction_example.csv')
        checks=dict(driver=default.splitlines(),fixed_run_sha256=file_digest(temp/'run.py'),
            default_repeat=True,synthetic_cases=int(y.case_id.nunique()),synthetic_rows=len(y),
            cases_repeat=True,synthetic_test_purpose='Interface only. No accuracy claim.',
            prediction_sha256=file_digest(temp/'prediction.csv'),zip_sha256=file_digest(ARCHIVE))
    (OUT/'course_checks.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    print(default)
    print('Repeated mock and official validation passed.',checks['synthetic_rows'],'synthetic points.')

if __name__=='__main__':smoke()
