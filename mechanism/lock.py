"""Seal the existing v2 artifacts byte-for-byte. Never rewrite the pre-review freeze."""
from pathlib import Path
import datetime
from hashlib import sha256
from zipfile import ZipFile
import json

ROOT=Path(__file__).resolve().parents[1]
STUDY=ROOT/'research'
BASE=ROOT/'output/baseline_v2.zip'
MANIFEST=BASE.with_suffix('.json')
SNAP='b2371eb1c39aeaf715327601e945953e9b0a4733f6db6c260e133dcd9b1d169d'
MODEL='8cb3f933c81a267c6c999464577a460c9973fd506e680850fa78fa07024f1d1a'

def digest(file):
    return sha256(file.read_bytes()).hexdigest()

def verify(create=False):
    archive=STUDY/'experiment_v2.zip'
    assert digest(archive)==SNAP
    manifest=json.loads((STUDY/'freeze.json').read_text(encoding='utf-8'))
    for name,h in manifest['sha256'].items():
        assert digest(ROOT/name)==h,name
    assert manifest['sha256']['research/candidate_v2/solution.py']==MODEL
    with ZipFile(archive) as z:
        assert z.testzip() is None
        names=z.namelist()
        assert len(names)==len(set(names))==146
        for name in names:
            assert name.startswith('research/') and '..' not in Path(name).parts
            assert z.read(name)==(ROOT/name).read_bytes(),name
    files=[STUDY/'freeze.json',STUDY/'candidate_v2/solution.py',STUDY/'candidate_v2.zip',
            ROOT/'Wanxiang_PV_Student/train.csv',STUDY/'results/primary.csv']
    if create and not BASE.exists():
        with BASE.open('xb') as fp:fp.write(archive.read_bytes())
    assert digest(BASE)==SNAP
    record=dict(snapshot_sha256=SNAP,model_sha256=MODEL,entries=len(names),algorithm='Main',
          prereview_freeze_utc=manifest['frozen_utc'],file_sha256={p.relative_to(ROOT).as_posix():digest(p) for p in files})
    if create and not MANIFEST.exists():
        with MANIFEST.open('x',encoding='utf-8') as fp:
            json.dump(dict(**record,sealed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()),fp,indent=2)
    stored=json.loads(MANIFEST.read_text(encoding='utf-8'))
    assert all(stored[k]==v for k,v in record.items())
    return stored

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--seal',action='store_true')
    print(json.dumps(verify(create=p.parse_args().seal),indent=2))
