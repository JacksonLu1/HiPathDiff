# 数据、划分与训练权重

项目整理日期为 2026-12-26。原始模型方案日期、实际训练时间和评估完成记录分别保存。各数据集使用独立的图集合、分区和检查点。

## 文件入口

| 数据集 | 整图 ID | 社区分区 | 训练与验证缓存 | 权重记录 | H1 训练曲线 |
|---|---|---|---|---|---|
| SBM | [splits](../data/sbm/splits.json) | [原分区](../data/sbm/raw/sbm_partitions_r2.pkl) · [清单](../data/sbm/hierarchy.json) | [processed](../data/sbm/processed) | [manifest](../saved_models/sbm/manifest.json) | [CSV](../results/sbm/training.csv) |
| Planar | [splits](../data/planar/splits.json) | [hierarchy](../data/planar/hierarchy.json) | [processed](../data/planar/processed) | [manifest](../saved_models/planar/manifest.json) | [CSV](../results/planar/training.csv) |
| IMDB-BINARY | [splits](../data/imdb_binary/splits.json) | [hierarchy](../data/imdb_binary/hierarchy.json) | [processed](../data/imdb_binary/processed) | [manifest](../saved_models/imdb_binary/manifest.json) | [CSV](../results/imdb_binary/training.csv) |

先按整图 ID 划分训练、验证与测试集，再在单张图内使用固定的社区划分。整图划分种子为 1234，Louvain 种子为 0。SBM 和 Planar 训练分辨率为 2，IMDB-BINARY 为 1。IMDB-BINARY 使用拓扑信息。每个数据集的 `raw/` 保存输入图，`splits.json` 保留原始 ID 顺序，`priors.json` 保存从训练检查点提取的训练集先验、输入输出维度和张量类型。

### 缓存样本数

| 数据集 | H2 训练 / 验证 | H1 训练 / 验证 | Glue 训练 / 验证 |
|---|---:|---:|---:|
| SBM | 128 / 32 | 2,001 / 555 | 276 / 42 |
| Planar | 128 / 32 | 1,170 / 295 | 2,411 / 616 |
| IMDB-BINARY | 640 / 160 | 1,754 / 449 | 1,342 / 352 |

H2 的一个样本是一张社区骨架，H1 的一个样本是一张社区内部图，Glue 的一个样本是一对相邻社区。批大小作用在各阶段的样本上。SBM 还保留三份原始测试缓存，正式整图评估使用 `splits.json` 指定的原始测试图。

`processed/` 下统一命名为 `<stage>_<split>.pt`。H1 训练和验证缓存、Glue 训练缓存与当时的运行输入逐字节相同。Planar 和 IMDB-BINARY 的 H2 训练、H2 验证和 Glue 验证缓存由同一冻结划分对应的归档补齐。这六份补充缓存用于独立训练阶段。正式结果直接使用原 H2、Glue 权重。没有重新划分整图或重新运行 Louvain 来替换训练数据。

## 模型选择

| 数据集 | H1 方案日期 | H1 轮数 / 更新步数 | H1 最优 / 次优 / 末轮 | H2 选用 epoch | Glue 选用 epoch | H2 与 Glue 来源日期 |
|---|---|---:|---:|---:|---:|---|
| SBM | 2026-12-18 | 5,000 / 1,255,000 | 2629 / 1829 / 4999 | 3869 | 2689 | 2026-11-25 |
| Planar | 2026-12-21 | 500 / 146,500 | 289 / 369 / 499 | 469 | 79 | 2026-10-26 |
| IMDB-BINARY | 2026-12-18 | 1,000 / 55,000 | 949 / 909 / 999 | 259 | 59 | 2026-11-03 |

epoch 索引从 0 开始。`h1.pt` 对应最低验证损失，`h1_runner_up.pt` 对应第二低，`h1_last.pt` 对应训练结束。`h2.pt` 和 `glue.pt` 为当时采样实际加载的共享阶段权重。H1 的初始化从头进行。训练集先验和冻结的共享阶段在复算时保持不变。

## 权重格式与可追溯性

每份 `.pt` 由原始 Lightning 检查点导出，包含 `state_dict`、`optimizer_states`、`lr_schedulers`、epoch、更新步数、数据集身份、层级、分区哈希和 H1 融合设置。模型配置和统计先验单独保存。原训练器的回调、日志对象、机器绝对路径已移除。

`manifest.json` 分别记录原始检查点 SHA-256、导出文件 SHA-256 和按名称、数据类型、形状、字节计算的参数摘要。15 个文件导出时共比对 18,411 个模型及优化器状态张量。原检查点与新文件的封装格式不同，导出的张量保持相同数值。

```python
from higgs.project import Project
from higgs.models import read_weights, restore_model

project = Project("planar")
project.check_files("data", "saved_models")
state = read_weights(project, "h1")
model = restore_model(project, "h1", weights=state)
print(state["epoch"], model.model.two_hop_edge.mlp)
```

[SHA256SUMS](../SHA256SUMS) 覆盖 `data/`、`saved_models/` 和 `results/`。校验命令还会对照训练曲线检查全部验证点、最优与次优选择和末轮更新步数。
