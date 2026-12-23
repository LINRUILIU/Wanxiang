# 次日光伏预测的开发记录

刘睿霖　·　2453712　·　随机过程课程

[主分支](https://github.com/LINRUILIU/Wanxiang/tree/main)提供正式报告、离线演示和三题的可运行代码。第三题采用 [V2](./research/candidate_v2/solution.py)。

本分支将已经完成的本地实验按研究阶段归档。各阶段的设计、冻结时间、结果和复核记录以原始实验文件为准。Git 提交日期是归档日期。

## 研究过程

| 阶段 | 方法与证据 |
| --- | --- |
| 三题基线 | [初版实验](./基线说明.md) · [滚动评测](./pvod.py) · [V1 验证](./evaluate_q3.py) |
| 方法搜索 | [实验计划](./research/00_实验计划.md) · [文献与方法取舍](./research/01_文献与实验取舍.md) · [状态与模拟](./research/02_状态与模拟.md) · [模型对照](./research/results/scoreboard.csv) |
| 选择 V2 | [三态模型与校正](./research/README.md) · [冻结记录](./research/freeze.json) · [分组与误判分析](./mechanism/README.md) |
| 检验 V3 | [改判试验](./v3/README.md) · [独立日期比较](./v3/results/assessment/primary.csv) |
| 误差来源 | [多云日均偏移](./cloud_offset/README.md) · [模拟条件下的风险](./nmae_floor/README.md) · [数据能支持的下限](./empirical_floor/README.md) |
| 复核与定稿 | [前两题复核](./pvod_review/README.md) · [复现实验](./交付/实验包/README.md) · [结果验收](./交付/实验包/验收记录/README.md) |
| 展示制作 | [报告排版](./报告工作区/融合稿/tex/main.tex) · [演示绘图与播放](./演示工作区_第二版/src/) · [三维场景](./演示工作区_第二版/art/) |

## 使用记录

- 复现正式结果请按[主分支运行说明](https://github.com/LINRUILIU/Wanxiang/blob/main/实验包/README.md)操作。
- 本分支的 `Wanxiang` 子模块固定在课程使用的上游版本。开发环境可用 `git submodule update --init Wanxiang` 恢复。第三题原始训练数据由课程学生包提供，开发时放在 `Wanxiang_PV_Student/train.csv`。
- 开发目录里的 `Wanxiang_PV_Student/solution.py` 保留 V1，以便与后续方案配对比较。V3 的改善集中在个别日期，最终选用 V2。
- 早期文档和校验脚本中提到的本地冻结压缩包、原始输入、模拟数据全集、二进制依赖和渲染缓存不随本分支分发。部分中间脚本需要这些文件。实验结果表和冻结记录保留了各阶段的比较依据。
