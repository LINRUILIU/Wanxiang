"""从期末项目目录离线检查路线 B、场站数据和第三题接口。"""

from hashlib import sha256
import subprocess
import sys
import tempfile
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
EXPERT = ROOT / "Wanxiang" / "packages" / "energy-expert"
STUDENT = ROOT / "Wanxiang_PV_Student"


def check_pvod():
    sys.path[:0] = [str(EXPERT), str(EXPERT / "examples")]
    from eneygyexpert.rolling_models import create_model
    from pvod_split_pipeline import load_station

    path = EXPERT / "dataset" / "PVOD" / "station00.csv"
    raw = pd.read_csv(path, usecols=["date_time"])
    frame = load_station(path)
    regular = frame.ds.diff().iloc[1:].eq(pd.Timedelta("15min")).all()
    if len(raw) != 28896 or len(frame) != 15802 or not regular:
        raise ValueError("请核对 station00.csv 或官方 load_station 的版本。")
    print(
        f"PVOD  原始 {len(raw):,} 行，官方加载后 {len(frame):,} 行，"
        f"{frame.ds.iloc[0]} 至 {frame.ds.iloc[-1]}"
    )
    for name in ("SeasonalNaive", "AutoRidge"):
        create_model(name, h=96, season_length=96)


def check_student():
    if STUDENT.with_suffix(".zip").exists():
        with ZipFile(STUDENT.with_suffix(".zip")) as archive:
            for name in ("run.py", "train.csv", "original_ridge.py"):
                ref = "solution.py" if name == "original_ridge.py" else name
                if (STUDENT / name).read_bytes() != archive.read(ref):
                    raise ValueError(f"{name} 与学生包原件不一致。")
    else:
        from evaluate_q3 import validate_source
        validate_source()
    original = (STUDENT / "solution.py").read_bytes() == (STUDENT / "original_ridge.py").read_bytes()
    data = pd.read_csv(STUDENT / "train.csv", parse_dates=["time"])
    if set(data.site) != {"A", "B", "C"} or data.isna().any().any():
        raise ValueError("场站集合不符或存在缺失记录。")
    expected = pd.date_range("2025-01-01", periods=365 * 96, freq="15min")
    for site, group in data.groupby("site"):
        if not pd.DatetimeIndex(group.time).equals(expected):
            raise ValueError(f"{site} 站的 15 分钟时间序列不完整或顺序不符。")
        if not np.isfinite(group.select_dtypes("number")).all().all():
            raise ValueError(f"{site} 站存在非有限数值。")
    print(f"学生包  {len(data):,} 行，三站时间完整，run.py 和 train.csv 与原件一致。")
    return original


def main():
    import os
    if sha256((EXPERT / "dataset/PVOD/station00.csv").read_bytes()).hexdigest() != (
            "d2bbc9f43c657d311df92b47b9d022679be9e47a8937dd7ab18d76e50cf47235"):
        raise ValueError("PVOD 数据校验失败")
    print(f"Python {sys.version.split()[0]} | NumPy {np.__version__} | pandas {pd.__version__}")
    check_pvod()
    original = check_student()
    # 在临时目录中运行合成示例，避免重写正式实验结果。
    python = [sys.executable, "-X", "utf8", "-B"]
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(
            [*python, str(EXPERT / "examples" / "quickstart.py")],
            cwd=tmp, check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, PYTHONPATH=str(EXPERT)),
        )
    print("路线 B  合成数据滚动评测通过。")
    print("第三题  " + ("原始基线" if original else "当前 solution.py"), flush=True)
    result = subprocess.run(
        [*python, "run.py"], cwd=STUDENT, check=True,
        stdout=subprocess.PIPE, encoding="utf-8",
    )
    print(result.stdout, end="")
    if original:
        reference = (ROOT / "results" / "q3" / "baseline.txt").read_text(encoding="utf-8")
        if result.stdout.splitlines() != reference.splitlines():
            raise ValueError("原版输出与保存的基线不一致，请核对依赖版本。")


if __name__ == "__main__":
    main()
