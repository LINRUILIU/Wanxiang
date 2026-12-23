"""Record existing Q1+Q2 once. Check immutable bytes on subsequent runs."""
import datetime
import hashlib
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
EXPERT = ROOT / "Wanxiang/packages/energy-expert"
COMMIT = "065315cc5542dcdc6963332a47c5f21e691dbae8"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    assert subprocess.check_output(["git", "-C", str(ROOT / "Wanxiang"), "rev-parse", "HEAD"], text=True).strip() == COMMIT
    assert not subprocess.check_output(["git", "-C", str(ROOT / "Wanxiang"), "status", "--short"])
    ref = json.loads((ROOT / "pvod_review/results/replay.json").read_text(encoding="utf-8"))
    assert len(ref["comparisons"]) == 18
    for name, settings in ref["comparisons"].items():
        assert settings["same_bytes"] and sha(ROOT / "results" / name) == settings["sha256"]
    assert sha(EXPERT / "dataset/PVOD/station00.csv") == ref["station_sha256"]
    src = [ROOT / n for n in ("pvod.py", "figures.py", "requirements.txt",
            "results/figures/q1_window.png", "results/figures/q2_failure.png")]
    for sub in ("results/q1", "results/q2", "pvod_review"):
        src.extend(p for p in (ROOT / sub).rglob("*") if p.is_file() and p.suffix != ".pyc")
    src += list((EXPERT / "eneygyexpert").rglob("*.py"))
    src += [EXPERT / "LICENSE", EXPERT / "examples/pvod_split_pipeline.py",
            EXPERT / "examples/pvod_models_pipeline.py", EXPERT / "dataset/PVOD/README.md"]
    files = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(src)}
    package = OUT / "q12_frozen.zip"
    marker = OUT / "q12_frozen.json"
    if not marker.exists():
        with ZipFile(package, "x", compression=ZIP_DEFLATED, compresslevel=7) as z:
            for name in files:
                z.write(ROOT / name, name)
        record = dict(frozen_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            q1="SeasonalNaive vs AutoRidge, Route B", q2="Four approaches, D split and history ablations",
            upstream=COMMIT, station_sha256=ref["station_sha256"], files=files, archive_sha256=sha(package))
        with marker.open("x", encoding="utf-8") as f:
            json.dump(record, f, ensure_ascii=False, indent=2)
    record = json.loads(marker.read_text(encoding="utf-8"))
    assert record["files"] == files and record["archive_sha256"] == sha(package)
    with ZipFile(package) as z:
        assert set(z.namelist()) == set(files)
        for name, h in files.items():
            assert hashlib.sha256(z.read(name)).hexdigest() == h
    print(record["frozen_utc"], len(files), "files verified", sha(package))


if __name__ == "__main__":
    main()
