"""Run the original course driver in an isolated directory with only the v3 ZIP."""
from protocol import *
from freeze import ASSESS, verify, STUDENT, FILES, ZIP
from interface import v3
from zipfile import ZipFile
from tempfile import TemporaryDirectory
import subprocess, shutil, re, pickle, ast

MOCK = STUDY/'synthetic/mock_2026'


def invoke(folder, *args):
    task = subprocess.run([sys.executable,'-E','-s','-B','run.py',*args], cwd=folder,
        capture_output=True,text=True,check=True,timeout=120)
    assert not task.stderr, task.stderr
    return task.stdout.strip()


def course():
    verify()
    scratch = ROOT/'tmp'
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix='pv3_',dir=scratch) as tmp:
        d = Path(tmp)
        with ZipFile(ZIP) as archive:
            assert archive.namelist()==FILES
            archive.extractall(d)
        assert digest(d/'run.py')==digest(STUDENT/'run.py')
        syntax = ast.parse((d/'solution.py').read_text(encoding='utf-8'))
        assert not any(isinstance(n,ast.ImportFrom) for n in ast.walk(syntax))
        assert [a.name for n in ast.walk(syntax) if isinstance(n,ast.Import) for a in n.names]==['numpy']
        shutil.copyfile(STUDENT/'train.csv',d/'train.csv')
        default = invoke(d)
        assert invoke(d)==default
        result = float(re.search(r'solution validation nMAE = ([\d.]+)%',default).group(1))
        expected = load('days',ASSESS).query("phase=='default'").v3.mean()
        assert abs(result-expected)<.000051

        cases = d/'cases'
        cases.mkdir()
        for name in ('history.csv','forecast.csv'):
            shutil.copyfile(MOCK/name,cases/name)
        invoke(d, 'cases', 'prediction.csv')
        invoke(d, 'cases', 'repeat.csv')
        assert digest(d/'repeat.csv')==digest(d/'prediction.csv')
        hist, fc = [pd.read_csv(cases/name,parse_dates=['time']) for name in ['history.csv','forecast.csv']]
        pred = pd.read_csv(d/'prediction.csv',parse_dates=['time'])
        assert pred.shape==(3456,3) and list(pred)==['case_id','time','prediction_mw']
        assert pred[['case_id','time']].equals(fc[['case_id','time']])
        assert pred.prediction_mw.between(0,fc.capacity_mw).all()
        assert (pred.loc[fc.nwp_ghi.eq(0),'prediction_mw']==0).all()
        assert fc.groupby('site').case_id.nunique().eq(12).all()
        assert hist.groupby('case_id').size().eq(672).all() and fc.groupby('case_id').size().eq(96).all()
        assert not pd.concat([hist,fc]).duplicated(['site','time']).any()
        assert list(fc.columns)==['case_id',*KNOWN]
        model = v3.fit(load_data(365))
        assert model[1] is not None
        snapshot = pickle.dumps(model,protocol=5)
        for cid in fc.case_id.unique()[::-1]:
            h = hist[hist.case_id==cid].drop(columns='case_id')
            f = fc[fc.case_id==cid].drop(columns='case_id')
            assert h.time.max()+pd.Timedelta(minutes=15)==f.time.min()
            v = v3.predict(model,h,f)
            np.testing.assert_allclose(v, pred.loc[pred.case_id==cid,'prediction_mw'],rtol=0,atol=1e-10)
        assert snapshot == pickle.dumps(model,protocol=5)

        # Exercise the two forecast fallbacks, with no forecast-day measurements.
        zero = f.assign(nwp_ghi=0.)
        np.testing.assert_array_equal(v3.predict(model,h,zero),np.zeros(96))
        irregular = f.copy()
        irregular.loc[irregular.nwp_ghi.idxmax(),'nwp_ghi'] *= 1.5
        np.testing.assert_allclose(v3.predict(model,h,irregular),
                                   v3.predict((model[0],None),h,irregular),rtol=0,atol=1e-12)
        assert snapshot == pickle.dumps(model,protocol=5)
        return dict(driver=default.splitlines(),default_repeat=True,raw_score=float(expected),
                driver_sha256=digest(d/'run.py'),zip_sha256=digest(ZIP),synthetic_cases=36,
                synthetic_points=len(pred),night_zero=True,capacity_bounds=True,forecast_fallback=True,
                reversed_order=True,model_unchanged=True,identical_repeats=True,
                mock_inputs=['history.csv','forecast.csv'],mock_prediction_sha256=digest(d/'prediction.csv'))


if __name__=='__main__':
    result=course()
    out=HERE/'course_checks.json'
    if out.exists():
        assert json.loads(out.read_text(encoding='utf-8'))==result
    else:
        dump(result,out)
    print(json.dumps(result,indent=2))
