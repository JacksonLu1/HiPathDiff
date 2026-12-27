# HiPathDiff 复现指南

在项目根目录运行下列命令。三个数据集名称分别为 `sbm`、`planar` 和 `imdb_binary`。命令行帮助可通过 `python -m higgs --help` 或 `python -m higgs sample --help` 查看。

## 1. 安装与核验

推荐使用 Python 3.10。原模型使用 PyTorch 2.0.1、PyG 2.3.1 和 PyTorch Lightning 1.7.7。为兼容旧版 Lightning 的依赖声明，安装时固定 pip 23.3.2。下面的 CPU 安装流程在 Windows 新环境中验证过。

```bash
python -m venv .venv
```

在 Windows PowerShell 中运行 `.\.venv\Scripts\Activate.ps1`，Linux 中运行 `source .venv/bin/activate`。随后执行

```bash
python -m pip install pip==23.3.2 setuptools==80.9.0 wheel==0.42.0
python -m pip install -r requirements.txt
python -m pip check
python -m higgs verify all
python -m unittest discover -s tests -v
```

使用 Conda 时可直接采用 [environment.yml](../environment.yml)。需要 NVIDIA GPU 的环境可先在独立环境中安装与驱动兼容的 PyTorch 构建。以下为 CUDA 11.8 示例。

```bash
conda create -n hipathdiff-gpu python=3.10 pip=23.3.2 setuptools=80.9.0 wheel -y
conda activate hipathdiff-gpu
python -m pip install torch==2.0.1 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m higgs verify all
```

- `verify all --files-only` 核对 350 项 SHA-256、整图 ID、分区设置、训练日志和验证选择。
- `verify all` 进一步读取 PyG 缓存，检查阶段、划分和参数形状，严格加载 15 个权重文件并验证张量摘要。每个检查点都按该阶段训练缓存的样本数、批大小和已训练轮数核对更新步数。
- 单元测试包含[组图复核](../tests/test_frozen_samples.py)。它从 280 张归档图恢复社区内部边与实际添加的跨社区边，重新组图，并逐一比对输出文件的 SHA-256。此测试不重新运行扩散采样。
- 训练和采样默认在可用时使用 GPU，可显式传入 `--device cpu` 或 `--device gpu`。评估使用 CPU。
- 原始 PyG 缓存和 NetworkX 样本使用 Python 对象序列化。请只读取可信来源的文件，替换文件前先核对身份和哈希。

## 2. 先复算归档结果

```bash
python -m higgs evaluate sbm --check
python -m higgs evaluate planar --check
python -m higgs evaluate imdb_binary --check
```

`--check` 使用随附的正式样本，核对 5 项 MMD、8 项结构统计及逐图数值。校验的绝对误差阈值为 `1e-8`。不同平台的数值库可能会影响谱分箱。每次计算写入新目录，输出 `table1.csv`、`table3.csv`、`per_graph.csv` 和 `evaluation.json`。

## 3. 从权重生成图

复算归档表、从权重重新采样、从头训练是三种不同的验证。复算使用固定图文件，可以逐项检查已有数值。重新采样会从噪声开始逐步去噪，同一种子也可能产生不同的离散边。完整重训还受到训练顺序、计算环境和验证选模的影响。比较新结果时请保留采样记录、设备和软件版本。

不传入权重路径时，采样器按数据集加载 `saved_models/<dataset>/{h2,h1,glue}.pt`。下面只生成一张图，并保留社区骨架、社区内部图和组图检查信息。

```bash
python -m higgs sample imdb_binary --count 1 --intermediates --output runs/example
python -m higgs evaluate imdb_binary --samples runs/example/samples --preview
```

`--preview` 将少量生成图与同数量的前几个测试 ID 对照，只用于调试。正式采样省略 `--count`，默认按原始测试集大小生成图。

```bash
python -m higgs sample sbm --output runs/sbm_draw
python -m higgs evaluate sbm --samples runs/sbm_draw/samples
```

采样目录中的 `recipe.json` 记录种子、权重哈希和反向步数。`samples.json` 记录逐图哈希。`samples/` 保存从 0 开始连续编号的 NetworkX 图。

| 采样参数 | SBM | Planar | IMDB-BINARY |
|---|---:|---:|---:|
| 默认图数 | 40 | 40 | 200 |
| H1 批大小 | 16 | 4 | 4 |
| Glue 批大小 | 5 | 1 | 1 |
| H1 类别索引 | 0 | 0 | 0 |
| Glue 有边类别索引 | 0 | 1 | 1 |
| H2 / H1 / Glue 反向步数 | 100 / 100 / 400 | 100 / 100 / 400 | 100 / 100 / 400 |

三套流程均按原始接口对 H2 和 H1 分别取最大连通分量。整体评估阶段有独立的连通分量策略。默认采样种子为 0，每批生成任务开始时设置一次。SBM 在设种子前初始化三个模型并复用。另两套配置在采样中按 H2、H1、Glue 的顺序实例化各阶段，以保持原来的随机数消耗顺序。CPU 和 CUDA 的随机数序列可产生不同的图。

## 4. 从头训练 H1

```bash
python -m higgs train planar --stage h1 --smoke
python -m higgs train planar --stage h1 --output runs/planar_h1
python -m higgs sample planar --h1 runs/planar_h1/h1.pt --output runs/planar_new
python -m higgs evaluate planar --samples runs/planar_new/samples
```

第一条命令只运行两次优化器更新，并执行验证和权重重载。第二条开始完整训练。训练使用冻结的训练集和验证集缓存，AdamW 学习率为 `2e-4`，权重衰减为 `1e-12`，种子为 0，每 10 轮按 `val/h1_total` 选择验证损失最低的权重。

H1 的训练输出包含 `recipe.json`、`logs/`、`checkpoints/`、`summary.json` 和可直接用于采样的 `h1.pt`。中断后可用同一配置和设备恢复已有训练任务。

```bash
python -m higgs train planar --stage h1 --resume runs/planar_h1
```

恢复使用该目录下的 Lightning `checkpoints/last.ckpt`。随项目分发的 `.pt` 保存模型与优化器状态，未携带旧训练器的日志对象和回调路径。`--resume` 专用于本项目训练生成的目录。

## 5. 单独训练 H2 或 Glue

随附结果使用冻结的 H2 与 Glue。若要独立训练其他阶段，可以沿用同一套数据缓存和阶段配置。新训练的权重只有在采样时显式指定才会生效。

```bash
python -m higgs train imdb_binary --stage h2 --output runs/imdb_h2
python -m higgs train imdb_binary --stage glue --output runs/imdb_glue
python -m higgs sample imdb_binary --h2 runs/imdb_h2/h2.pt --glue runs/imdb_glue/glue.pt --output runs/imdb_custom
```

每次执行训练、采样或评估时，`--output` 指向一个尚未使用的目录。省略该参数将自动创建带时间戳的 `runs/<dataset>/` 子目录。仓库内原始数据、模型和结果目录受写入保护。
