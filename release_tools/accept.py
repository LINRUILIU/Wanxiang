"""Validate final local artifacts without writing to any sealed code or result file."""
import json
import re
from zipfile import ZipFile
import pandas as pd
import numpy as np
from package import ROOT, OUT, PKG, SUBMIT, OFFLINE, INPUTS, SYN
from freeze import sha


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def main():
    if not __debug__:
        raise RuntimeError('Assertions are required')
    tmp=ROOT/"tmp"
    a=load(PKG/"验收记录/clean.json")
    b=load(tmp/"zip_replay/verification.json")
    assert a["status"]==b["status"]=="passed"
    assert a["csv_count"]==b["csv_count"]==35
    assert a["source_and_data_sha256"]==b["source_and_data_sha256"]
    assert a["packages"]==b["packages"] and len(a["packages"])==45
    assert not b["plots_differing_pixels"] and len(b["files"])==42
    for name,entry in b["files"].items():
        if name!="results/q1/selection.json":
            assert entry["same_bytes"] and a["files"][name]==entry
    initial=load(tmp/"accept_initial.json")
    assert {i['name'] for i in initial}=={"pip","setuptools"}
    installed={r['name'].lower():r['version'] for r in load(tmp/"accept_installed.json")}
    assert len(installed)==47
    one=(tmp/"q3_min_result.txt").read_text(encoding="utf-8-sig").strip()
    assert '1.2357%' in one and '2.4727%' in one
    assert "No broken requirements found" in (tmp/"q123_offline.log").read_text(encoding="utf-8-sig")
    with ZipFile(SUBMIT) as s,ZipFile(OFFLINE) as o,ZipFile(SYN) as syn:
        assert not s.testzip() and not o.testzip() and not syn.testzip()
        assert all(s.read(n)==o.read('实验包/'+n)==(tmp/"压缩包验收"/n).read_bytes()==(PKG/n).read_bytes()
                   for n in s.namelist())
        assert len([n for n in o.namelist() if n.endswith(".whl")])==45
        assert o.read(INPUTS.name)==INPUTS.read_bytes()
        assert s.read('simulation_plan.json')==syn.read('simulation_plan.json')
        assert s.read('versions.json')==syn.read('versions.json')
        assert not any(n.endswith(('station00.csv','train.csv')) for n in s.namelist())
        assert len(syn.namelist())==514
    g=pd.read_csv(OUT/"V2_128批原版复跑.csv")
    assert not g.duplicated(["calendar","seed"]).any() and len(g)==128 and g.rows.eq(3456).all()
    assert g.max_point_diff_MW.max()<1e-8 and g.max_score_diff_pp.max()<1e-8
    assert np.max(np.abs(g[["A","B","C"]].mean(axis=1)-g.ABC))<1e-12
    synthetic=pd.read_csv(PKG/"results/simulation/scores.csv")
    observed=synthetic[synthetic.method.eq("V2")&synthetic.site.eq("ABC")].set_index("calendar")
    np.testing.assert_allclose(g.groupby("calendar").ABC.mean().sort_index(),observed["mean"].sort_index(),atol=1e-10)
    status=dict(publication="local_only",q1_q2="frozen",q3="v2",
        deliverable="code, results, requirements and instructions only",
        q12_snapshot_matches=True,archive_verified=True,raw_inputs_separate=True,
        fresh_environment_before_install=initial,pip_check="passed",minimal_q3=one,
        fresh_runs=2,clean_sources_identical=True,csv_byte_matches=35,plots_pixel_matches=3,
        matched_result_files=42,normalized_json="results/q1/selection.json (memory addresses only)",
        original_driver_batches=len(g),station_days=len(g)*36,original_driver_points=int(g.rows.sum()),
        max_score_difference_pp=float(g.max_score_diff_pp.max()),
        max_point_difference_MW=float(g.max_point_diff_MW.max()),
        synthetic_nmae_pct=g.groupby("calendar").ABC.mean().to_dict(),
        delivery_archives={f.name:dict(bytes=f.stat().st_size,sha256=sha(f))
                          for f in (SUBMIT,OFFLINE,INPUTS,SYN,OUT/"q12_frozen.zip",OUT/"q3_v2.zip")},
        clean_zip_run=b)
    path=OUT/"三题复现验收.json"
    if not path.exists():
        path.write_text(json.dumps(status,indent=2,ensure_ascii=False),encoding="utf-8")
    assert load(path)==status
    print(path,b["stages"])
    print(json.dumps({k:v for k,v in status.items() if k not in ("delivery_archives","clean_zip_run")},indent=2))


if __name__=="__main__":
    main()
