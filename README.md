# HiPathDiff

**Hierarchical Path-Aware Diffusion for Graph Generation**

路径感知的分层图扩散生成模型

面向 SBM、Planar 和 IMDB-BINARY 的分层图生成项目。模型先用 Beta 扩散生成社区骨架，再按社区条件生成内部图，最后用离散 Glue 补全跨社区边。三个数据集共用一套代码，通过数据集名称选择路径融合方式、训练预算和权重。

**[模型结构](docs/architecture.md) · [训练与采样](docs/reproduction.md) · [评估结果](docs/results.md) · [数据与权重说明](docs/assets.md)**

## 快速开始

项目已包含原始图数据、整图划分、社区分区、处理后的训练缓存、训练权重和 280 张正式采样图。克隆后可直接验证文件或复算指标。

```bash
git clone https://github.com/JacksonLu1/HiPathDiff.git
cd HiPathDiff
conda env create -f environment.yml
conda activate hipathdiff
python -m higgs verify all
python -m higgs evaluate sbm --check
python -m higgs evaluate planar --check
python -m higgs evaluate imdb_binary --check
```

这三条评估命令使用随附的 40 张 SBM、40 张 Planar 和 200 张 IMDB-BINARY 采样图，重新计算 Table 1 和 Table 3 并逐项对照归档值。

若要独立检验预训练模型，请用 `sample` 重新生成图，再用 `evaluate --samples` 指向新样本。即使种子相同，重新采样的图和指标也可能有差异。安装步骤、GPU 环境和输出说明见[复现指南](docs/reproduction.md)。

## 选择数据集

| 数据集 | 整图训练 / 验证 / 测试 | 训练 r | H1 路径 | 融合 MLP | 激活 | H1 轮数 | 批大小 |
|---|---:|---:|---|---|---|---:|---:|
| [SBM](configs/sbm.yaml) | 128 / 32 / 40 | 2 | 两条连续边 | 192 → 64 → 64 | SiLU | 5,000 | 8 |
| [Planar](configs/planar.yaml) | 128 / 32 / 40 | 2 | 两条连续边 | 192 → 128 → 64 | GELU | 500 | 4 |
| [IMDB-BINARY](configs/imdb_binary.yaml) | 640 / 160 / 200 | 1 | 当前相邻节点对 | 192 → 64 → 64 | SiLU | 1,000 | 32 |

H1 采用 4 层、8 头 Graph Transformer。节点与路径边分别给出 64 维表示，双投影两跳均值再提供 64 维信息。三者按节点对融合，通过图级 sigmoid 门控更新边特征。各数据集的 H1 从头训练，H2 和 Glue 复用各自已选定的权重。

## 常用命令

下面的示例从 IMDB-BINARY 预训练权重生成一张完整图。`--preview` 只检查流程，正式评估使用完整测试集规模。

```bash
python -m higgs sample imdb_binary --count 1 --output runs/demo
python -m higgs evaluate imdb_binary --samples runs/demo/samples --preview
```

对 SBM 做两次参数更新、验证并重载选中的权重。

```bash
python -m higgs train sbm --stage h1 --smoke
```

正式训练和采样可使用同一个数据集配置。每次运行写入新的输出目录，仓库内的权重和参考结果保持不变。

```bash
python -m higgs train planar --stage h1 --output runs/planar_train
python -m higgs sample planar --h1 runs/planar_train/h1.pt --output runs/planar_draw
python -m higgs evaluate planar --samples runs/planar_draw/samples
```

## Table 1

下表使用各数据集随附的验证最优 H1 和冻结的 H2、Glue，每列越低越好。不同数据集使用各自的测试图，评估范围见[指标说明](docs/results.md)。

| 数据集 | 生成图数 | Nodes ↓ | Degree ↓ | Clustering ↓ | Eccentricity ↓ | Spectre ↓ |
|---|---:|---:|---:|---:|---:|---:|
| [SBM](results/sbm/table1.csv) | 40 | 0.490321 | 0.093030 | 0.014321 | 0.012413 | 0.083910 |
| [Planar](results/planar/table1.csv) | 40 | 0.696133 | 0.072424 | 0.316185 | 0.080271 | 0.613488 |
| [IMDB-BINARY](results/imdb_binary/table1.csv) | 200 | 0.165018 | 0.068363 | 0.191529 | 0.176481 | 0.021973 |

## 代码与文件

| 位置 | 内容 |
|---|---|
| [configs/](configs) | 三套数据集配置和三个阶段的共享模型参数 |
| [dgd/](dgd) | Beta H1、Beta H2、离散 Glue、图 Transformer 和[路径融合](dgd/models/path_fusion.py) |
| [higgs/](higgs) | [训练](higgs/train.py)、[采样](higgs/sample.py)、[组图](higgs/sampling.py)、[评估](higgs/evaluate.py)和[校验](higgs/verify.py) |
| [data/](data) | 原始图、整图 ID、社区划分、训练集先验和 PyG 缓存 |
| [saved_models/](saved_models) | 每套数据的 H1 最优、次优、末轮权重及 H2、Glue 最优权重 |
| [results/](results) | 训练 CSV、完整采样图、Table 1、Table 3、逐图统计 |
| [论文绘图](docs/sbm_figures.md) | 用已存档图复现 SBM 整图对照，以及三个数据集的社区分位数图与原版、彩色社区图 |
| [tests/](tests) | 路径枚举、填充掩码、组图、配置与指标测试 |
| [SHA256SUMS](SHA256SUMS) | 随附数据、权重和结果的完整性校验清单 |

本项目基于 [HiGGs](https://github.com/higgs-neurips-23/HiGGs) 和 [DiGress](https://github.com/cvignac/DiGress) 的图生成实现，采用 HOG-Diff 的 RW/SPD 输入编码。使用前请阅读[来源与使用说明](NOTICE.md)及 [HOG-Diff 组件声明](THIRD_PARTY_NOTICES_HOG_RW.md)。
