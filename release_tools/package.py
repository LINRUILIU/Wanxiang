"""Create and re-open a deterministic coursework archive, excluding raw inputs."""
from pathlib import Path
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
import json
import hashlib
import re
import os
import sys
import shutil
import freeze

ROOT=Path(__file__).resolve().parents[1]
PKG=ROOT/"交付/实验包"
OUT=ROOT/"output"
SUBMIT=OUT/"2453712_刘睿霖_三题代码与实验结果.zip"
INPUTS=OUT/"复现输入_仅本地.zip"
SYN=OUT/"V2_模拟验证_128批.zip"
OFFLINE=OUT/"2453712_本地离线复现_Windows_x64.zip"
WHEELS=ROOT/".tools/course_wheels"


def put(z,name,content):
    info=ZipInfo(name,(2026,12,22,0,0,0))
    info.external_attr=0o100644 << 16
    z.writestr(info,content,compress_type=ZIP_DEFLATED,compresslevel=5)


def pack():
    freeze.main()
    verify=json.loads((ROOT/"tmp/clean_replay/verification.json").read_text(encoding="utf-8"))
    assert verify['status']=='passed' and verify['csv_count']==35 and len(verify['files'])==42
    assert not verify['plots_differing_pixels']
    assert all(v['same_bytes'] for n,v in verify['files'].items() if n!='results/q1/selection.json')
    for filename,sha in verify["source_and_data_sha256"].items():
        if not filename.endswith(".csv"):
            assert freeze.sha(PKG/filename)==sha,filename
    for src,name in [(OUT/"V2_128批原版复跑.csv","batches.csv"),
                     (OUT/"q3_public_verification.json","public.json"),
                     (ROOT/"tmp/clean_replay/verification.json","clean.json")]:
        shutil.copyfile(src,PKG/"验收记录"/name)
    files={p.relative_to(PKG).as_posix():p for p in sorted(PKG.rglob("*"))
           if p.is_file() and p.name!="SHA256SUMS.txt"}
    assert all(p.suffix in (".csv",".md",".txt",".py",".png",".json") or p.name=="LICENSE"
               for p in files.values())
    assert not any(p.name in ("train.csv","station00.csv") for p in files.values())
    assert [k for k in files if k.endswith('/solution.py')]==["q3/solution.py"]
    assert [k for k in files if k.endswith('/run.py')]==["q3/run.py"]
    with ZipFile(ROOT/"Wanxiang_PV_Student.zip") as student,ZipFile(OUT/"q3_v2.zip") as v2:
        assert student.read('run.py')==files['q3/run.py'].read_bytes()==v2.read("run.py")
        assert v2.read("solution.py")==files["q3/solution.py"].read_bytes()
    hashes="".join(f"{freeze.sha(f)}  {name}\n" for name,f in files.items())
    manifest=PKG/"SHA256SUMS.txt"
    manifest.write_bytes(hashes.encode("utf-8"))
    files[manifest.name]=manifest
    for name in ("README.md","实验结果索引.md","验收记录/README.md"):
        p=files[name]
        for link in re.findall(r"\]\(([^)]+)\)",p.read_text(encoding="utf-8")):
            if not link.startswith("https:"):
                assert (p.parent/link).exists(),link
    for f in files.values():
        if f.suffix==".py":
            compile(f.read_bytes(),str(f),"exec")
    with ZipFile(SUBMIT,"x") as z:
        for n,p in files.items():
            put(z,n,p.read_bytes())
    with ZipFile(SUBMIT) as z:
        assert z.testzip() is None and len(z.namelist())==len(files)
        assert all(z.read(name)==p.read_bytes() for name,p in files.items())
    print(SUBMIT,len(files),SUBMIT.stat().st_size,freeze.sha(SUBMIT))


def offline():
    # Deliberately local only. No executable Python installation or site-packages are bundled.
    wheels=sorted(WHEELS.glob("*.whl"))
    assert len(wheels)==45
    with ZipFile(OFFLINE,"x") as z:
        z.write(INPUTS,INPUTS.name)
        with ZipFile(SUBMIT) as src:
            for name in src.namelist():
                put(z,"实验包/"+name,src.read(name))
        for w in wheels:
            z.write(w,"wheels/"+w.name)
        for name in ["离线运行.md","offline.py"]:
            z.write(ROOT/"release_tools"/name,name)
    with ZipFile(OFFLINE) as z:
        assert z.testzip() is None
    print(OFFLINE,OFFLINE.stat().st_size,freeze.sha(OFFLINE))


if __name__=="__main__":
    if "offline" in sys.argv:
        offline()
    else:
        pack()
