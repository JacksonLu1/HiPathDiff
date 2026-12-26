# 来源与使用说明

- [HiGGs](https://github.com/higgs-neurips-23/HiGGs) 提供分层图生成、社区配对和组图的基础实现。SBM 的原始划分记录在 [author_split.json](data/sbm/author_split.json)。
- [DiGress](https://github.com/cvignac/DiGress) 提供图 Transformer 与离散去噪方法。Glue 沿用 HiGGs 的 edge-DiGress 实现。
- [HOG-Diff 的输入编码](https://github.com/Yiminghh/HOG-Diff/blob/main/models/utils.py) 来自 Yiming Huang 和 Tolga Birdal。引入的 RW/SPD 代码适用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，版权、变更及原始文件标识见[原组件声明](THIRD_PARTY_NOTICES_HOG_RW.md)。
- [DGN](https://github.com/Saro00/DGN) 的特征实现由原代码保留来源标注。混合 MMD 延续 HiGGs、DiGress、[GRAN](https://github.com/lrjconan/GRAN) 等项目的直方图和核函数实现。
- SBM 和 Planar 保留原始图集合。IMDB-BINARY 使用 [TU 数据集](https://www.chrsmrrs.com/graphkerneldatasets/IMDB-BINARY.zip) 的拓扑表示，数据来源与原始哈希见[数据清单](data/imdb_binary/hierarchy.json)。

本项目整理了条件 Beta 扩散、路径融合、冻结数据加载、采样和评估入口。仓库中保留的第三方实现及数据遵循各自的来源声明和许可条件。
