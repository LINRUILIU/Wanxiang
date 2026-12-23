"""Materialize pinned sources. Inputs remain in a separate local-only ZIP."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import hashlib
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'release_tools'))
import freeze
OUT = ROOT / "output"
PKG = ROOT / "交付/实验包"
EXP = "Wanxiang/packages/energy-expert/"
DATA = {EXP+"dataset/PVOD/station00.csv":ROOT/(EXP+"dataset/PVOD/station00.csv"),
        "q3/train.csv":ROOT/"Wanxiang_PV_Student/train.csv"}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def save(name, payload):
    p = PKG / name
    p.parent.mkdir(exist_ok=True, parents=True)
    if not p.exists():
        p.write_bytes(payload)
    assert p.read_bytes() == payload, p


def main():
    freeze.main()
    q12 = json.loads((OUT/"q12_frozen.json").read_text("utf-8"))
    q3 = json.loads((OUT/"q3_v2.json").read_text("utf-8"))
    v2 = json.loads((ROOT/"research/freeze.json").read_text("utf-8"))["sha256"]
    with ZipFile(OUT/"q12_frozen.zip") as z:
        for name in z.namelist():
            b = z.read(name)
            if name in ("pvod.py","pvod_review/diagnose.py") or name.startswith("Wanxiang/"):
                save(name,b)
            elif name == "requirements.txt":
                save(name,b.rstrip()+b"\nhmmlearn==0.3.3\n")
            elif name == "figures.py":
                main = 'if __name__ == "__main__":\n    q1()\n    q2()\n'
                t = b.decode().split("def q3():")[0].replace("three report exhibits","two PVOD exhibits")
                save(name, (t+main).encode())
            elif name.startswith(("results/","pvod_review/results/")) and not name.endswith(("replay.json","run.log")):
                if name.endswith("selection.json"):
                    b = re.sub(rb" at 0x[0-9A-Fa-f]+",b"",b)
                save(name,b)
    assert freeze.sha(OUT/'q3_v2.zip') == q3['sha256']
    with ZipFile(OUT/'q3_v2.zip') as z, ZipFile(ROOT/'Wanxiang_PV_Student.zip') as raw:
        for name in ('run.py','solution.py','requirements.txt'):
            b = z.read(name)
            assert digest(b) == v2['research/candidate_v2/'+name]
            save("q3/"+name,b)
        assert raw.read("run.py")==z.read("run.py")
        assert raw.read("train.csv")==DATA["q3/train.csv"].read_bytes()
        assert digest(raw.read("solution.py"))==v2['Wanxiang_PV_Student/original_ridge.py']
        save("experiments/original_ridge.py",raw.read("solution.py"))
    old = (ROOT/"Wanxiang_PV_Student/solution.py").read_bytes()
    assert digest(old)==v2['Wanxiang_PV_Student/solution.py']
    save("experiments/previous_v1.py",old)

    # Keep the existing research simulator's generation and fitting routines.
    # Strip only unrelated CLI/diagnostic branches, filesystem defaults and extra models.
    def part(filename):
        b = (ROOT / "research" / filename).read_bytes()
        assert digest(b) == v2["research/"+filename]
        return b.decode("utf-8").replace("\r\n","\n")
    c = part("common.py")
    c = ('"""Day matrices and power conversion for the simulator."""\nimport numpy as np\nimport pandas as pd\n'
         +c[c.index("N = 96"):c.index("SEED =")]+c[c.index("def arrays"):c.index("def save")]
         +c[c.index("def response"):])
    save("simulator/common.py",c.encode())
    save("simulator/sky.py",part("sky.py").encode())
    s = part("states.py").split("def hold(")[0].replace("from itertools import groupby\n","")
    save("simulator/states.py",s.encode())
    s = part("simulate.py")
    s = (s[:s.index("from states import")]+"from states import fit_daily, normalise\n"
        +"from scipy.ndimage import gaussian_filter1d\n\n"+s[s.index("def markov_counts"):s.index("def remap")]
        +s[s.index("class Simulator"):s.index("        self.weather=")])
    save("simulator/simulate.py",s.encode())
    s = part("structured.py").split("def profile(")[0].replace("Simulator,SIM_SEEDS,SYN,diagnostics","Simulator")
    save("simulator/structured.py",s.encode())
    inputs = {name:freeze.sha(p) for name,p in DATA.items()}
    assert list(inputs.values())==[q12['station_sha256'],v2["Wanxiang_PV_Student/train.csv"]]
    inputs_zip = OUT/"复现输入_仅本地.zip"
    if not inputs_zip.exists():
        with ZipFile(inputs_zip,"x",compression=ZIP_DEFLATED) as z:
            for name,p in DATA.items():
                z.write(p,name)
    with ZipFile(inputs_zip) as z:
        assert {name:digest(z.read(name)) for name in z.namelist()} == inputs
    manifest = dict(upstream_commit=q12['upstream'], q12_locked=q12["frozen_utc"],
                    q12_snapshot=q12["archive_sha256"], q3="v2", inputs=inputs,
                    solution=q3["solution_sha256"], run=q3["original_run_sha256"],
                    original=v2['Wanxiang_PV_Student/original_ridge.py'],
                    previous=v2['Wanxiang_PV_Student/solution.py'])
    save("versions.json",(json.dumps(manifest, indent=2)+"\n").encode())
    print(PKG,inputs_zip)


if __name__=="__main__":
    main()
