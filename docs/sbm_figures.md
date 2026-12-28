# 复现整图与社区图

这两条命令读取项目里的固定测试划分和已生成的样本。无需训练、采样、下载权重或占用 GPU。正文的整图和社区图只使用 SBM。三套数据的社区图单独导出。

## 运行

使用项目 README 中的 Python 3.10 环境。系统需安装带有 `sfdp` 的 Graphviz，构建 PyGraphviz 还需要 Graphviz 的头文件和库。在仓库根目录执行以下命令。

```sh
sfdp -V
python -m pip install -r higgs/notepad_code/requirements.txt
python -m unittest tests.test_sbm_figures
python -m higgs.notepad_code.sbm_figures --output runs/sbm-figures
python -m higgs.notepad_code.community_figures --output runs/community-figures
```

每次选用一个新目录。程序会拒绝覆盖已有结果。默认只画测试集和 HiPathDiff，社区分位数图只有一条生成曲线。需要同时给出对照方法时，使用下文的可选输入。

### 绘图函数与离线运行

HiGGs 论文 *Size Matters: Large Graph Generation with HiGGs* 的社区示例取自 Facebook Page-Page 大图。这里沿用其社区绘图方法，将每张测试图和生成图分别划分社区，再汇总节点。没有将独立样本拼成一个观测网络。

默认从 HiGGs 上游提交 `adcacee559f840cb4b12538ef263cf959a241f04` 的 `higgs/notepad_code` 读取两份笔记本。`_higgs.py` 按 SHA-256 检查整份文件和五个函数定义，仅提取对应函数，不执行训练、示例或文件操作单元。

| 文件 | 使用的函数 |
|---|---|
| `sampled_vs_real_sbm.ipynb` | `vis_big_graph` |
| `sampled_vs_real.ipynb` | `vis_communities`、`all_metric`、`qqplot`、`qq_plots_comms` |

离线运行时，在命令后加 `--notebooks PATH`，指向存放以上两份原始笔记本的同一个文件夹。请保留原始字节和换行符。不同 Graphviz 版本或平台可能改变布局位置。可用清单中的图拓扑、社区成员和分位数核对内容。非交互后端提示无法弹窗不影响保存。

### 带对照样本的可选复现

若持有对应批次的对照样本，可按下列结构存放。对照文件不随仓库发布。为防止混入不同批次，程序会核对 `_sbm.py` 中的文件摘要、图数量和邻接矩阵。每个 `generated.npz` 包含按数字顺序排列的 `g0` 至 `g39` 或 `g199`，每项为无自环、对称的二值邻接矩阵。`GTRANS` 是归档目录名，图中标为 GTRANS-GW。

```text
baselines/
  sbm/HiGen/generated.npz
  sbm/MGCL/generated.npz
  sbm/MomentNet/generated.npz
  sbm/GTRANS/generated.npz
  planar/HiGen/generated.npz
  imdb_binary/HiGen/generated.npz
```

```sh
python -m higgs.notepad_code.sbm_figures --baselines baselines/sbm --output runs/sbm-paper
python -m higgs.notepad_code.community_figures --baselines baselines --output runs/three-datasets
```

第一条命令在整图部分包含全部四组对照，在社区部分选用结果表中排在第一位的 HiGen。第二条命令只读取三组 HiGen 样本。没有对照文件时直接运行默认命令即可。

## 如何读图

- `whole/*.png` 使用原作 `vis_big_graph`，每组包含 40 个 SBM 图。每个面板独立布局，相同位置不代表配对样本。原绘图函数可能看不到孤立节点。
- `communities/*.png` 和各数据集的 `original/*.png` 保留 `vis_communities` 的原始输出，Graphviz 采用 SFDP 布局。它按节点的 `target` 属性设色。缺失这个字段时可能只画边，字段取值相同则颜色相同。
- `original.pdf` 按 Planar、SBM、IMDB-BINARY 排列，每个数据集占一页，另存各页的 `comparison.pdf` 和 `comparison.png`。图中的 Original 指冻结测试集的原始图。社区面板直接嵌入上游函数导出的 PNG，保留节点属性，不使用社区编号上色。
- `community_qq.pdf` 的横轴为原图分位数，纵轴为采样分位数。带对照时直接运行原笔记本第 10 号代码单元中的 `qq_plots_comms`（从 0 编号），只将图例中写死的名称替换为实际方法名。保留封闭的四边坐标框、原始标记、橙绿配色和度的双对数轴。三幅图都用 100 个等间隔分位点和最近观测值算法。零值参与统计并保存在 CSV 中，无法在对数轴上显示。单曲线模式调用同一笔记本的 `qqplot`，使用相同的坐标定义。
- 每个面板展示固定顺序下前五个社区。所有保留节点以相同权重进入分位数计算。展示部分不按外观或大小筛选。图下方的统计量对应全部社区。

在本次 SBM 批次中，原图和 HiGen 的节点没有 `target` 属性，HiPathDiff 的节点全部为 `0`。原代码在有多种节点标签时可画出多种颜色。本项目保留实际属性，未按社区重新赋值。`manifest.json` 记录了全部节点和图示社区的属性分布。

## 数据口径

| 数据集 | 每组整图数 | 取图范围 | Louvain 评估分辨率 |
|---|---:|---|---:|
| Planar | 40 | 每图最大连通分量 | 1 |
| SBM | 40 | 完整图 | 2 |
| IMDB-BINARY | 200 | 每图最大连通分量 | 1 |

整图划分种子为 1234。测试集按保存的整图 ID 顺序读取，生成集按采样文件序号递增读取。对每张图单独执行无权 Louvain，随机种子为 0。表中分辨率只用于评估，训练划分保持不变。

离心率取社区诱导子图内该节点到可达节点的最大距离。SBM 正文的全部 956 个社区均连通。三数据集附图中，IMDB-BINARY 的 HiGen 样本有一个 5 节点社区分成两个连通分量，附图按分量计算距离，社区计数保持不变。整图评估表沿用项目的节点对最短路直方图，二者含义不同。

`graphs.csv` 保存逐图编号与拓扑摘要。`communities.csv` 给出每个社区的成员及是否展示。`community_qq.csv` 给出绘图的分位点。`manifest.json` 记录环境、统计量、上游版本和文件校验值。脚本只读取随项目提供且已核对完整性的样本，请在可信的项目副本中运行。
