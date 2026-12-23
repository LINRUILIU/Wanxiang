"""Seal and verify the single v3 candidate before scoring the additional windows."""
from protocol import *
from interface import SELECTED
from datetime import datetime, timezone
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ZIP = HERE/'candidate_v3.zip'
RECORD = HERE/'freeze.json'
STUDENT = ROOT/'Wanxiang_PV_Student'
FILES = ['solution.py', 'run.py', 'requirements.txt', 'README.md']
ASSESS = OUT/'assessment'


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def write_zip(dst, entries):
    with ZipFile(dst, 'x', compression=ZIP_DEFLATED) as z:
        for name, src in entries:
            item = ZipInfo(name, date_time=(2026, 12, 22, 0, 0, 0))
            item.compress_type = ZIP_DEFLATED
            item.external_attr = 0o100644 << 16
            z.writestr(item, src.read_bytes())


def check_zip():
    assert digest(STUDENT/'run.py') == digest(DIST/'run.py')
    with ZipFile(ZIP) as z:
        assert z.namelist() == FILES and z.testzip() is None
        for name in FILES:
            assert z.read(name) == (DIST/name).read_bytes()


def sources():
    inputs = [FIX/'results'/f'{k}.csv' for k in ['next_windows','observed_states','budget_days']]
    inputs += [STUDENT/'train.csv', STUDENT/'run.py', STUDY/'results/paired_cases.csv',
               STUDY/'candidate_v2/solution.py', ROOT/'output/baseline_v2.json', FIX/'validation.json']
    inputs += sorted(FIX.glob('*.py'))
    src = [HERE/f for f in ('protocol.py','transition.py','development.py','response.py',
        'increments.py','power_test.py','scenarios.py','interface.py','freeze.py','evaluate.py')]
    src += [DIST/file for file in FILES] + [ZIP]
    src += sorted(HERE.glob('0[012]_*.md'))
    src += sorted(OUT.glob('*.csv')) + [OUT/'prior_decision.json']
    assert len([p for p in src if p.suffix == '.md']) == 4
    assert (OUT/'interface_dev.csv') in src and (OUT/'sim_trials.csv') in src
    return sorted(inputs + src)


def manifest():
    baseline = lock.verify()
    check_zip()
    return dict(candidate=SELECTED, sha256={p.relative_to(ROOT).as_posix():digest(p) for p in sources()},
                baseline=baseline['snapshot_sha256'], bootstrap_seed=SEED, resamples=10000,
                counts=dict(dev=300, review=105, new=270), selection='dev and simulated data only')


def verify():
    if not RECORD.exists():
        raise RuntimeError('Use freeze.py --seal before scoring')
    record = json.loads(RECORD.read_text(encoding='utf-8'))
    assert {key:value for key,value in record.items() if key != 'frozen_utc'} == manifest()
    return record


def seal():
    if RECORD.exists() or ASSESS.exists():
        raise FileExistsError('This release has already been sealed or scored.')
    verify_calendars()
    assert load('interface_dev').points.sum() == 300*N
    assert load('sim_trials').query('method==@SELECTED').shape[0] == 96
    if not ZIP.exists():
        write_zip(ZIP, [(name, DIST/name) for name in FILES])
    record = manifest()
    with RECORD.open('x', encoding='utf-8') as f:
        json.dump(dict(frozen_utc=utcnow(), **record),f,ensure_ascii=False,indent=2)
    return verify()


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Run this check without -O')
    rec = seal() if sys.argv[1:] == ['--seal'] else verify()
    print(rec['candidate'], rec['frozen_utc'], len(rec['sha256']), 'files verified')
    print('ZIP SHA-256', digest(ZIP))
