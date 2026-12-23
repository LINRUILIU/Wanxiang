"""Check and run the selected Q3 version without changing the original v1 experiment."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parent
PACKAGE=ROOT/'output/q3_v2.zip'
PIN='bd8dc2cc21af7dd16b160f4ab932e5a5a58ec482538fc20acba04306c01611a9'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not __debug__:
        raise ValueError('Run without -O to enable verification.')
    original=ROOT/'research/candidate_v2.zip'
    student=ROOT/'Wanxiang_PV_Student'
    assert sha(original)==PIN
    if PACKAGE.exists():
        assert sha(PACKAGE)==PIN
    source=PACKAGE if PACKAGE.exists() else original
    with tempfile.TemporaryDirectory(prefix='q3_selected_') as tmp:
        folder=Path(tmp)
        with ZipFile(source) as z:
            files=['solution.py','run.py','requirements.txt','README.md']
            assert sorted(z.namelist())==sorted(files) and z.testzip() is None
            for name in files:
                content=z.read(name)
                assert content==(ROOT/'research/candidate_v2'/name).read_bytes()
                (folder/name).write_bytes(content)
        with ZipFile(ROOT/'Wanxiang_PV_Student.zip') as z:
            assert (folder/'run.py').read_bytes()==(student/'run.py').read_bytes()==z.read('run.py')
            data=z.read('train.csv')
            assert (student/'train.csv').read_bytes()==data
            (folder/'train.csv').write_bytes(data)
        run=subprocess.run([sys.executable,'-X','utf8','-B','run.py'],cwd=folder,check=True,
                     stdout=subprocess.PIPE,encoding='utf-8',env=dict(os.environ,PYTHONUTF8='1'))
        assert '1.2357%' in run.stdout,run.stdout
        result=dict(question=3,selected='v2',archive='q3_v2.zip',sha256=PIN,
                    solution_sha256=sha(folder/'solution.py'),original_run_sha256=sha(folder/'run.py'),
                    student_training_file_in_package=False,window_days=8,local_station_days=12,
                    local_result=run.stdout.strip(),submitted=False)
    if not PACKAGE.exists():
        with PACKAGE.open('xb') as f:f.write(original.read_bytes())
    assert sha(PACKAGE)==PIN
    decision=PACKAGE.with_suffix('.json')
    if not decision.exists():
        with decision.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,ensure_ascii=False)
    else:
        assert json.loads(decision.read_text(encoding='utf-8'))==result
    print('Q3 v2',PACKAGE,flush=True)
    print(run.stdout.strip())


if __name__=='__main__':main()
