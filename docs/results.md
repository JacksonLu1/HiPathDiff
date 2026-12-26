# 生成结果与评估口径

三个数据集各自使用完整的测试图集合。下表由随附的 CSV 汇总，保留六位小数。原始 CSV 保留计算精度。

| 数据集 | Table 1 | Table 3 | 逐图明细 | 采样图 |
|---|---|---|---|---|
| SBM | [MMD](../results/sbm/table1.csv) | [结构统计](../results/sbm/table3.csv) | [每张图](../results/sbm/per_graph.csv) | [40 张](../results/sbm/samples) |
| Planar | [MMD](../results/planar/table1.csv) | [结构统计](../results/planar/table3.csv) | [每张图](../results/planar/per_graph.csv) | [40 张](../results/planar/samples) |
| IMDB-BINARY | [MMD](../results/imdb_binary/table1.csv) | [结构统计](../results/imdb_binary/table3.csv) | [每张图](../results/imdb_binary/per_graph.csv) | [200 张](../results/imdb_binary/samples) |

## Table 1

两个样本集合的有偏 MMD² 包含核矩阵对角项。数值越小，说明对应统计量上的两个分布越接近。

| 数据集 | Nodes | Degree | Clustering | Eccentricity | Spectre |
|---|---:|---:|---:|---:|---:|
| SBM | 0.490321 | 0.093030 | 0.014321 | 0.012413 | 0.083910 |
| Planar | 0.696133 | 0.072424 | 0.316185 | 0.080271 | 0.613488 |
| IMDB-BINARY | 0.165018 | 0.068363 | 0.191529 | 0.176481 | 0.021973 |

| 指标 | 核函数 | 统计量和参数 |
|---|---|---|
| Nodes | Gaussian-TV | 每个集合一张图规模直方图，σ = 1 |
| Degree | Gaussian-EMD | 逐图节点度直方图，σ = 1，距离缩放因子 1 |
| Clustering | Gaussian-EMD | 节点聚类系数，范围 [0, 1]，100 箱，σ = 0.1，距离缩放因子 100 |
| Eccentricity | Gaussian | 最大连通分量上的全点对最短路径直方图，含自身距离，逐图自动取范围，50 箱，σ = 1 |
| Spectre | Gaussian-EMD | 归一化拉普拉斯矩阵的全部特征值，范围 [−0.00001, 2]，200 箱，σ = 1 |

Eccentricity 沿用历史列名，具体计算使用全点对路径长度。该项的直方图除以总数，其他四项除以总数加 1e−6。Spectre 在进入 MMD 前还单独做一次频数归一化。

## Table 3

每格按「真实图均值 / 生成图均值」显示。NC 表示社区数，MedianCommunitySize 先对单图的社区大小取中位数，再对图集合求平均。

| 指标 | SBM | Planar | IMDB-BINARY |
|---|---:|---:|---:|
| Nodes | 107.850000 / 96.300000 | 64.000000 / 62.775000 | 18.370000 / 18.675000 |
| Edges | 521.875000 / 453.675000 | 177.925000 / 180.300000 | 84.145000 / 98.540000 |
| Diameter | 5.400000 / 5.075000 | 7.225000 / 6.150000 | 1.905000 / 2.520000 |
| NC | 6.550000 / 7.750000 | 5.575000 / 6.575000 | 2.750000 / 2.430000 |
| MedianCommunitySize | 18.862500 / 12.800000 | 11.837500 / 9.425000 | 7.575000 / 7.345000 |
| Clustering | 0.276489 / 0.271532 | 0.465096 / 0.412014 | 0.945020 / 0.882009 |
| Density | 0.098985 / 0.127572 | 0.088256 / 0.094695 | 0.503264 / 0.543660 |
| Transitivity | 0.275986 / 0.261935 | 0.403467 / 0.347149 | 0.765856 / 0.831060 |

SBM 以整图计算统计量，直径及最短路径使用最大连通分量，社区检测分辨率为 2。Planar 和 IMDB-BINARY 先分别取真实图与生成图的最大连通分量，社区检测分辨率为 1。三套社区统计均使用 Louvain、种子 0 和无权重边。训练阶段与评估阶段的分辨率单独配置，Planar 的训练分辨率为 2。

原始 SBM 汇总 CSV 记录均值，另两套还包含总体标准差。项目统一评估入口为三套数据都计算均值和总体标准差，保留原 CSV 的已有字段用于核验。

## 复算

```bash
python -m higgs evaluate sbm --check
python -m higgs evaluate planar --check
python -m higgs evaluate imdb_binary --check
```

随附 280 张生成图已对照 280 张测试图重新计算。Table 1 的最大绝对差约为 3.33 × 10⁻¹⁶，Table 3 归档字段与逐图统计的最大绝对差为 0。该项检查使用存档样本。另按默认种子在 CUDA 上分别新生成了三套数据的首张图，三份图文件的 SHA-256 都与归档一致。

评估逻辑见 [evaluate.py](../higgs/evaluate.py) 和 [metrics.py](../higgs/metrics.py)。
