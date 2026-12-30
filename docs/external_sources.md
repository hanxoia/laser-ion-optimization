# 图 3(e)–(h) 的归档数据与验证范围

图 3(e)–(g) 为原有的质子能量图 3(h) 增加了三个观测指标。四张图来自**同一次二维扫描**，共享 143 个工况，每个工况记录一组 15 发的均值。分别回放可以检验更换观测指标后，采样策略的表现是否一致。按工况计，样本量仍为 143，结果不能证明策略能推广到另一次实验或另一台装置。[原论文图 3 图注及第 3 节](https://doi.org/10.1017/hpl.2023.23)

## 数组与单位

按[作者绘图脚本](https://zenodo.org/records/7886359/files/Fig3_plotting.py)第 38、45–50、64–109 行与[作者原图](https://zenodo.org/records/7886359/files/Automation_2D_scan_plots.png)核对，四张图共用横轴 `u[0]`（靶位置，μm）和纵轴 `v[0]`（像散系数，μm）。通量由原作者按各自在整次二维扫描中的观测最大值归一化。[论文图 3 图注](https://www.cambridge.org/core/journals/high-power-laser-science-and-engineering/article/automated-control-and-optimization-of-laserdriven-ion-acceleration/067E7D12CC7461E51E51B426BC7BDC40)

| 图号 | 原数组 | 组内平均的指标 | 单位 |
|---|---|---|---|
| 3(e) | `I[0]` | 归一化电子通量 | 无量纲 |
| 3(f) | `I[1]` | 归一化质子通量 | 无量纲 |
| 3(g) | `I[2]` | 探测到的电子平均能量 | MeV |
| 3(h) | `I[3]` | 质子能量第 95 百分位数 | MeV |

静态读取[原始数组 Fig3c_data.pickle](https://zenodo.org/records/7886359/files/Fig3c_data.pickle)后，按列优先顺序还原为 11 行 × 13 列。每张图都有 143 个有限值，保留原有零值。图 3(g) 的最大值约为 2.81716 MeV，超过[绘图脚本第 82 行](https://zenodo.org/records/7886359/files/Fig3_plotting.py)的色标上限 2.75 MeV。回放使用数组中的数值，不按色标截断。[文件校验值与原始表转换说明](../data/README.md)

## 署名与许可

B. Loughran 等（2023），*Automated control and optimization of laser-driven ion acceleration: Data*，[Zenodo 7886359](https://doi.org/10.5281/zenodo.7886359)，[完整作者名单](../data/README.md)。本项目将原始数组整理为按工况排列的数据表，派生表沿用[知识共享署名 4.0 国际许可协议（CC BY 4.0）](https://creativecommons.org/licenses/by/4.0/)。离线回放和评分由本项目另行计算。
