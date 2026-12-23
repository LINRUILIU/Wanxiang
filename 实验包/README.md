# 随机过程期末作业 · 代码与实验结果

刘睿霖　2453712　单人组　[GitHub 账号 LINRUILIU](https://github.com/LINRUILIU) · [小组 Fork](https://github.com/LINRUILIU/Wanxiang)

第一题和第二题使用 [Wanxiang 路线 B](https://github.com/LINRUILIU/Wanxiang/tree/065315cc5542dcdc6963332a47c5f21e691dbae8/packages/energy-expert) 的固定版本。第三题评测入口为 [q3/run.py](q3/run.py)，同目录的 [solution.py](q3/solution.py) 是选定的 V2。其余目录用于复现实验。各项结果见[实验结果索引](实验结果索引.md)。

## 1. 准备环境和数据

完整复现环境为 Windows 11 x64、CPython 3.11.18、CPU 单线程数值计算。完整版本见 [requirements.txt](requirements.txt)。解压后从本文件所在目录打开 PowerShell，以 UTF-8 运行。首次安装可使用网络，运行实验无需联网、API 密钥或 GPU。

```powershell
py -3.11 -X utf8 -m venv .venv
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $python -X utf8 -m pip install -r requirements.txt
& $python -X utf8 -m pip check
```

使用课程原始数据，保持原文件内容与换行。若有配套的本地输入压缩包，可跳过手动放置，在第 2 节指定输入包。代码包不含两份原始训练文件。

| 原始文件 | 包内应放的位置 |
| --- | --- |
| Wanxiang 固定版本中的 station00.csv | `Wanxiang/packages/energy-expert/dataset/PVOD/station00.csv` |
| 教师学生包中的 train.csv | `q3/train.csv` |

[版本清单](versions.json)记录原始输入、原版评测脚本、模型和基线的 SHA-256。前两题所需上游源码、两个示例脚本及 [MIT 许可证](Wanxiang/packages/energy-expert/LICENSE)已随附。原始数据说明见 [PVOD README](Wanxiang/packages/energy-expert/dataset/PVOD/README.md)。

## 2. 完整复现

按上表放好数据后执行下面的命令。每次指定一个尚不存在的输出目录。

```powershell
& $python -X utf8 -B reproduce.py --out reproduced
```

如果把本地输入包放在本目录的上一级，用以下命令代替上面的命令。脚本会把数据读入临时目录。

```powershell
& $python -X utf8 -B reproduce.py --inputs '..\复现输入_仅本地.zip' --out reproduced
```

[复现程序](reproduce.py)只把源码、版本配置和两份原始输入放入空工作目录。依次重跑官方滚动评测、四模型比较、前两题补充实验、原图、第三题公开验证与模拟验证。训练和预测全部完成后，再将新结果与随包记录比较。原结果保持不变。

- `reproduced/verification.json` 记录版本、每步耗时、文件摘要、数值偏差和图像像素比较。CSV 数值核对容差为绝对 10⁻⁸、相对 10⁻¹⁰。模型对象的临时内存地址不参与 JSON 比较。图像可能因系统字体而有差异。
- `reproduced/run.log` 记录各阶段输出。官方搜索日志另见 `reproduced/results/q1/run.log`。
- 只核对正式实验与公开数据时加 `--skip-simulation`。要另存 128 批生成数据，可在完整复现命令后加 `--archive batches.zip`。压缩包内每批的 `cases/` 只含历史和预报，`score/` 单独存放真值和预测。
- 生成批次压缩包后可执行 `& $python -X utf8 -B check_batches.py batches.zip --out batch_check.csv`。如未放置 `q3/train.csv`，追加 `--inputs '..\复现输入_仅本地.zip'`。此步骤使用原版脚本逐批核对，运行时只提供该批输入和完整公开训练集。

## 3. 仅运行第三题

单独使用 [q3](q3/) 时，把学生包原始 `train.csv` 放到该目录。只需 NumPy 1.26.4 和 pandas 2.1.4。以下第一条评测命令在公开训练集末段做默认验证，第二条仅用于已有批量输入目录的情形。

```powershell
Set-Location q3
& $python -X utf8 -m pip install -r requirements.txt
& $python -X utf8 -B run.py
& $python -X utf8 -B run.py cases predictions.csv
```

默认验证输出应为 SeasonalNaive 2.4727%、solution 1.2357%。批量模式接收 `cases/history.csv` 与 `cases/forecast.csv`。每个样本单站 672 行历史和 96 行预报，输出 96 个有限的 MW 值。V2 只依赖传入的数据，无外部读写和样本间状态更新。

## 4. 代码、参数及随机性

| 文件 | 作用 |
| --- | --- |
| [pvod.py](pvod.py) | 调用官方 `pvod_models_pipeline.py`，保存实际命令参数。第二题复用同一组逐点预测，增加 DirectRidge 和 ExtraTrees |
| [pvod_review/diagnose.py](pvod_review/diagnose.py) | 重建第一题权重，复核场景、异常窗口、相同时刻历史消融及配对重抽 |
| [figures.py](figures.py) | 从前两题的逐点输出重绘功率与天气曲线。支持中文字体缺失时回退英文 |
| [public.py](public.py) | 原版程序基线复核、9 次时间截点、V1/V2 对照和 3 项消融 |
| [simulate_final.py](simulate_final.py) · [模拟方案](simulation_plan.json) | 生成两类日历下的新天气和功率序列，逐站、逐批评分，检查独立性 |
| [check_batches.py](check_batches.py) | 用原版 run.py 独立回放已生成的每一批，重新按站等权评分 |

官方搜索种子 0，选图种子 42，ExtraTrees 和三窗配对重抽种子 2453712，重抽 20,000 次。第一题预测长度、步长、季节周期均为 96，滚动上下文 672，3 次参数抽取，验证保留前 2 名。第三题 V2 使用确定性初始化。模拟器拟合的初值种子为 17、47、89、131，两组生成种子依次为 245371200 至 245371263、245371264 至 245371327。数值库按单线程运行。
