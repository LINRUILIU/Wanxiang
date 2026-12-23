"""Rebuild the private lab copy locally, using only bundled Windows CPython 3.11 wheels."""
import argparse
import hashlib
import sys
import os
import platform
import struct
import subprocess
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PKG=ROOT/"实验包"


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--prepare-only",action="store_true")
    parser.add_argument("--out",type=Path,default=ROOT/"reproduced")
    options=parser.parse_args()
    if sys.version_info[:2]!=(3,11) or sys.platform!="win32" or struct.calcsize("P")!=8 or platform.machine().lower() not in ("x86_64","amd64"):
        raise SystemExit("Use CPython 3.11 (Windows x64).")
    for row in (PKG/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        h,fn=row.split("  ",1)
        if hashlib.sha256((PKG/fn).read_bytes()).hexdigest()!=h:
            raise ValueError("Package mismatch: "+fn)
    dest=options.out.resolve()
    if not options.prepare_only and dest.exists():
        raise FileExistsError("Choose a new --out directory")
    env=dict(os.environ,PYTHONUTF8="1",PYTHONPATH="",PYTHONNOUSERSITE="1",
             PIP_DISABLE_PIP_VERSION_CHECK="1",PIP_CONFIG_FILE=os.devnull,PIP_NO_INDEX="1")
    venv=ROOT/".venv"
    py=venv/"Scripts/python.exe"
    def run(cmd):
        subprocess.run(cmd,env=env,cwd=ROOT,check=True)
    if not py.exists():
        run([sys.executable,"-I","-X","utf8","-m","venv",venv])
    run([py,"-I","-X","utf8","-m","pip","install","--no-index","--no-cache-dir","--no-compile",
         "--find-links",ROOT/"wheels","-r",PKG/"requirements.txt"])
    run([py,"-I","-X","utf8","-m","pip","check"])
    if not options.prepare_only:
        run([py,"-X","utf8","-B","-s",PKG/"reproduce.py","--inputs",ROOT/"复现输入_仅本地.zip","--out",dest])


if __name__=="__main__":
    main()
