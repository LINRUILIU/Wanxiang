"""Rebuild from clean code + two raw files. Reference outputs are opened only after execution."""
import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from time import monotonic
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def check_environment():
    req = (ROOT/"requirements.txt").read_text(encoding="utf-8").splitlines()
    packages={}
    for line in req:
        if not line.strip() or line.startswith("#"):
            continue
        name,version=line.split("==")
        installed=metadata.version(name)
        if installed!=version:
            raise RuntimeError(f"Expected {line}, found {installed}. Install requirements.txt first.")
        packages[name]=installed
    return packages


def prepare(work,inputs):
    m=json.loads((ROOT/"versions.json").read_text(encoding="utf-8"))
    # Staging allowlist: do not copy predictions, metrics, models, font caches or external paths.
    sources=["pvod.py","figures.py","pvod_review/diagnose.py","public.py","simulate_final.py",
             "versions.json","simulation_plan.json"]
    for folder in ["Wanxiang","q3","experiments","simulator"]:
        sources.extend(p.relative_to(ROOT).as_posix() for p in (ROOT/folder).rglob("*.py"))
    for name in sources:
        dest=work/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(ROOT/name,dest)
    for name,key in [("q3/solution.py","solution"),("q3/run.py","run"),
                     ("experiments/original_ridge.py","original"),("experiments/previous_v1.py","previous")]:
        if sha(work/name)!=m[key]:
            raise ValueError("Unrecognized version: "+name)
    for name,h in m["inputs"].items():
        dest=work/name
        dest.parent.mkdir(exist_ok=True,parents=True)
        if inputs:
            with ZipFile(inputs) as z:
                dest.write_bytes(z.read(name))
        else:
            if not (ROOT/name).exists():
                raise FileNotFoundError(f"Supply --inputs ZIP or place the original file at {name}")
            shutil.copyfile(ROOT/name,dest)
        if sha(dest)!=h:
            raise ValueError("Raw input differs from the original: "+name)
    assert not (work/"results").exists() and not (work/"pvod_review/results").exists()
    return {n:sha(work/n) for n in [*sources,*m["inputs"]]}


def compare(src,ref):
    import numpy as np
    import pandas as pd
    from PIL import Image
    same=sha(src)==sha(ref)
    item=dict(same_bytes=same,sha256=sha(src))
    if ref.suffix==".csv":
        x,y=pd.read_csv(src),pd.read_csv(ref)
        pd.testing.assert_frame_equal(x,y,check_exact=False,atol=1e-8,rtol=1e-10)
        numeric=x.select_dtypes(include="number").columns
        delta=(x[numeric]-y[numeric]).abs().max().max() if len(numeric) else 0.
        item.update(rows=len(x),max_abs_diff=float(delta) if np.isfinite(delta) else 0.)
    elif ref.suffix==".json":
        def read(p):
            t=re.sub(r" at 0x[a-fA-F0-9]+","",p.read_text(encoding="utf-8"))
            return json.loads(t)
        assert read(src)==read(ref),ref.name
    elif ref.suffix==".png":
        with Image.open(src) as a,Image.open(ref) as b:
            assert a.size[0]>400 and a.size[1]>150
            item["same_pixels"]=a.size==b.size and np.array_equal(np.asarray(a),np.asarray(b))
    else:
        assert src.read_text(encoding="utf-8")==ref.read_text(encoding="utf-8")
    return item


def main():
    if not __debug__:
        raise RuntimeError("Use standard Python without -O.")
    parser=argparse.ArgumentParser()
    parser.add_argument("--inputs",type=Path,help="Optional ZIP with the two unmodified raw files")
    parser.add_argument("--out",type=Path,default=Path("reproduced"),help="New output directory")
    parser.add_argument("--skip-simulation",action="store_true",help="Run Q1, Q2 and all public Q3 checks only")
    parser.add_argument("--archive",type=Path,help="Also retain all 128 generated batches in this new ZIP")
    args=parser.parse_args()
    if args.archive and (args.skip_simulation or args.archive.exists()):
        parser.error("Use a new ZIP name for --archive, and include simulation.")
    dest=args.out.resolve()
    if dest.exists():
        raise FileExistsError(f"Choose an unused --out directory: {dest}")
    report=dict(python=platform.python_version(),platform=platform.platform(),packages=check_environment(),
                reference_free_start=True,simulate=not args.skip_simulation,stages={},files={})
    dest.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="pv_rebuild_") as name:
        work=Path(name)
        report["source_and_data_sha256"]=prepare(work,args.inputs)
        env=dict(os.environ,PYTHONPATH="",PYTHONNOUSERSITE="1",PYTHONUTF8="1",PYTHONDONTWRITEBYTECODE="1",
                 OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
                 PYTHONHASHSEED="0",MPLBACKEND="Agg",MPLCONFIGDIR=str(work/"mpl"),
                 NUMBA_CACHE_DIR=str(work/"numba"),PIP_NO_INDEX="1")
        commands=[["pvod.py"],["pvod_review/diagnose.py"],["figures.py"],["public.py"]]
        if not args.skip_simulation:
            commands.append(["simulate_final.py"]+(["--archive",str(args.archive.resolve())] if args.archive else []))
        with (dest/"run.log").open("w",encoding="utf-8") as log:
            for cmd in commands:
                print("Running",cmd[0],flush=True)
                start=monotonic()
                proc=subprocess.run([sys.executable,"-X","utf8","-s","-B","-u",*cmd],cwd=work,
                                    stdout=log,stderr=subprocess.STDOUT,env=env)
                if proc.returncode:
                    detail=work/"results/q1/run.log"
                    if detail.exists():
                        shutil.copyfile(detail,dest/"q1_run.log")
                    raise RuntimeError(f"{cmd[0]} failed, see {dest/'run.log'}")
                report["stages"][cmd[0]]=round(monotonic()-start,3)
        for folder in ("results","pvod_review/results"):
            shutil.copytree(work/folder,dest/folder)
        assert all(sha(work/f)==value for f,value in report["source_and_data_sha256"].items())
    # Verification is intentionally outside the temporary training directory.
    def inventory(base):
        return {p.relative_to(base).as_posix() for folder in ("results","pvod_review/results")
                for p in (base/folder).rglob("*") if p.is_file() and p.suffix!=".log"
                and not (args.skip_simulation and "simulation" in p.relative_to(base).parts)}
    files=inventory(ROOT)
    generated=inventory(dest)
    if generated!=files:
        raise ValueError(f"Missing {files-generated}, unexpected {generated-files}")
    for path in sorted(files):
        report["files"][path]=compare(dest/path,ROOT/path)
    report["csv_count"]=sum(k.endswith(".csv") for k in files)
    report["plots_differing_pixels"]=[k for k,v in report["files"].items() if v.get("same_pixels") is False]
    report["status"]="passed"
    (dest/"verification.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    print("Verified",report["csv_count"],"CSV tables and",len(files),"files in total.")
    print("Plots with differing rendering (e.g. fonts):",report["plots_differing_pixels"])
    print(dest/"verification.json")


if __name__=="__main__":
    main()
