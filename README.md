# 次日光伏功率预测

随机过程课程期末作业　·　刘睿霖　·　2453712　·　单人组

同一座光伏电站在相邻两天的 05:45，实测功率从 4.36 降至 1.68。实验从昨日同刻的功率出发，比较天气变化下的预测方法，再用七日观测和次日气象预报推断天气状态，分状态校正辐照度并估计功率。

| 材料 | 内容 |
| --- | --- |
| [实验报告](./2453712_刘睿霖_实验报告.pdf) | 三题的研究设计、方法、误差分析与结论 |
| [课堂演示](./光伏预测.html) | 单文件离线放映，共 36 幕，连播 6 分 23 秒 |
| [实验包](./实验包/) | [依赖与运行说明](./实验包/README.md) · [结果索引](./实验包/实验结果索引.md) · [复现记录](./实验包/验收记录/README.md) |

## 观看演示

[下载主分支](https://github.com/LINRUILIU/Wanxiang/archive/refs/heads/main.zip)并解压，用 Chrome 或 Edge 打开 `光伏预测.html`。按 **F** 全屏，方向键翻页，**R** 重播当前幕，**P** 暂停或继续，**Shift + A** 从头连播。

## 复现实验

- 第一、二题使用[万象路线 B 的固定版本](https://github.com/SLAI-wanxiang-automl/Wanxiang/tree/065315cc5542dcdc6963332a47c5f21e691dbae8/packages/energy-expert)。[滚动预测与模型比较](./实验包/pvod.py)和[误差分析](./实验包/pvod_review/diagnose.py)共用同一组测试窗口。
- 第三题采用 [V2 预测程序](./实验包/q3/solution.py)。将课程学生包中的原始 `train.csv` 放入 `实验包/q3/`，按[依赖清单](./实验包/q3/requirements.txt)安装后，在该目录执行 `python run.py`。评测入口为[课程原版脚本](./实验包/q3/run.py)。
- 完整复现所需的两份输入、环境版本、随机种子与命令见[实验包说明](./实验包/README.md)。[开发分支](https://github.com/LINRUILIU/Wanxiang/tree/dev)保存候选模型、对照试验与分析过程。
