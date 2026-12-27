# 图 3(h) 数据来源、单位与转换

**数据集**　B. Loughran 等（2023-05-02），*Automated control and optimization of laser-driven ion acceleration: Data*，Zenodo [10.5281/zenodo.7886359](https://doi.org/10.5281/zenodo.7886359)，[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。本项目沿用该许可分发派生数据表，保留原作者署名。原作者提供实验数据，本仓库的采样结果由独立回放计算。

**完整作者**　B. Loughran、M. J. V. Streeter、H. Ahmed、S. Astbury、M. Balcazar、M. Borghesi、N. Bourgeois、C. B. Curry、S. J. D. Dann、S. DiIorio、N. P. Dover、T. Dzelzainis、O. C. Ettlinger、M. Gauthier、L. Giuffrida、G. D. Glenn、S. H. Glenzer、J. S. Green、R. J. Gray、G. S. Hicks、C. Hyland、V. Istokskaia、M. King、D. Margarone、O. McCusker、P. McKenna、Z. Najmudin、C. Parisuaña、P. Parsons、C. Spindloe、D. R. Symes、A. G. R. Thomas、F. Treffert、N. Xu、C. A. J. Palmer。

**论文定位**　B. Loughran 等，*High Power Laser Science and Engineering* 11，e35（2023），[DOI 10.1017/hpl.2023.23](https://doi.org/10.1017/hpl.2023.23)，图 3(h) 与图注。每个工况对应一个含 15 发的实验组，横纵坐标是靶位置和像散，图中质子能量指标为组内平均的第 95 百分位能量。图 2 与图 5 的扫描或优化数据均未参与此回放。

## 从数据集重建

[原始绘图脚本](https://zenodo.org/records/7886359/files/Fig3_plotting.py) 第 45、46、50 行给出图 3(h) 的对应数组。原始文件 [Fig3c_data.pickle](https://zenodo.org/records/7886359/files/Fig3c_data.pickle) 共 5,640 字节，Zenodo 公布的 MD5 为 `f526d36accd8b21a8fa814d743bb8a04`。本项目固定使用这一版本。下载后先校验 SHA-256，再通过 `pickletools.genops` 静态读取浮点数缓冲区，全程不执行文件内的对象构造指令或作者绘图脚本。

| CSV 列 | 原数组及处理 |
|---|---|
| `point_id` | 按行从 0 编号，编号 = 行号 × 13 + 列号 |
| `z_um` | `u[0]`，13 个横坐标，μm |
| `astig_um` | `v[0]`，11 个纵坐标，μm |
| `energy_mev` | `I[3]`，按原文件记录的 Fortran 顺序恢复为 11 行 × 13 列，MeV |

坐标统一保留一位小数以消除浮点尾差，能量以 17 位有效数字写出。原图的其他三块数组未进入模型。横轴从左往右、纵轴从下至上增大。无插补、删点或分位数重算。

在仓库根目录运行以下命令可从 Zenodo 原件生成派生表并重新拟合。已有本地文件时，可用 `--source 路径` 替换 `--download`。

```bash
python -m src.prepare --download --out build/scan.csv
python -m src.run --data build/scan.csv --out build/rebuilt
```

- 原件 SHA-256 为 `7c58568362e47cff62837d3ab5b62f41332788cb6d898291145ad3c73e2a3921`。
- [scan.csv](scan.csv) SHA-256 为 `0931699c8e017665fc04b93782a3f50588ac573ca264cc880bd2e3a6b545fc2a`。

[返回项目页](../README.md) · [提取脚本](../src/prepare.py)
