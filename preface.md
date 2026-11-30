## 序：图没有网格，但消息可以传递

图像是规则网格，文本是线性序列，图两者都不是。节点数量可变、每个节点的邻居数量可变、邻居之间没有固定顺序、整张图没有全局坐标。要把这样的数据喂给神经网络，先得回答一个朴素又顽固的问题：怎样的映射既对节点重排不敏感，又能利用边的结构？

主流答案在概念上极其简单：每个节点收集邻居特征做一次聚合，再和自己的特征合并，得到新表示；堆上若干层，一个节点就融合了多跳邻居的信息。这套范式统一叫 `message passing`，几乎所有现代 `graph neural network` 都能放进去理解。从 `ChebNet` 的谱域近似，到 `GCN` 的一阶简化、`GraphSAGE` 的归纳式聚合、`GAT` 的注意力加权、`GIN` 的表达力边界，再到 `oversmoothing` 与 `over-squashing` 两套深层化病理、`graph transformer` 的全局交互与 `GraphRAG` 的检索增强，都是在这套范式上做加减法。

**分工**：与《图数据库入门手册》不同，那本讲图数据怎么建模、存储与查询；与《统计学习方法精读》不同，那本讲经典机器学习算法；与《主流AI技术精读》不同，那本讲大模型栈。这本只讲一件事：当数据本身是一张图，怎么把节点、边与结构变成可训练的表示，怎么把它做大做深，怎么判断它到底学到了没有。

## 一个提醒：明确不写

**明确不写**：谱图理论的完整数学推导、拉普拉斯矩阵特征分解的逐行证明、各类模型的榜单排名与版本时间线、具体框架的 API 参数表与调参手册、图数据库的存储引擎细节。这些要么超出语料边界，要么由相邻的书承担。文中出现的比例、规模与速度数字一律标注「综合报告口径」，只帮助建立量级直觉，不作论文结论；十二关的顺序与「范式 / 病理 / 系统」三层读法是编排者组织全书的叙事线，属延伸，非语料原文。

## 图学习全景图

```text
+------------------------------------------------------------------+
| GRAPH NEURAL NETWORKS: TWELVE GATES OF ONE GRAPH                   |
|                                                                  |
| [1] non-Euclid -> [2] spectral/GCN -> [3] inductive -> [4] sample |
| [5] attention -> [6] expressive -> [7] MPNN -> [8] hetero/rel     |
| [9] deep patho -> [10] transformer -> [11] GraphRAG -> [12] ship   |
|                                                                  |
| message passing is the frame   scale and depth are the walls      |
+------------------------------------------------------------------+
```

这不是一张模型清单，而是「一张图从原始数据走到可靠预测，约束依次落在哪里」：先认清非欧结构与三类任务，再走谱域到 `GCN` 的基线、`inductive learning` 与采样把图做大，然后才轮到注意力、表达力、`MPNN` 范式、异质关系；越往后越是深层化病理、全局交互、`GraphRAG` 与工程落地。越往后，代价越不是换个模型，而是显存、采样方差与评测口径。

## 十二关速查表

| 关 | 主题 | 一句话 |
|---|---|---|
| 1 | 非欧结构 | `message passing` 用聚合统一图学习，先分清 `node classification` 与 `graph classification` |
| 2 | 谱域与 GCN | `graph Laplacian` 经 `ChebNet` 到 `GCN`，本质是 `low-pass filter` |
| 3 | 归纳与直推 | `GraphSAGE` 学的是聚合器，`inductive learning` 才能泛化到新节点 |
| 4 | 采样与划分 | `neighbor sampling` 压扇出，`GraphSAINT` 采子图，`Cluster-GCN` 靠图划分 |
| 5 | 注意力 | `GAT` 给每条边学权重，区分邻居重要性但有显存代价 |
| 6 | 表达力 | `GIN` 把判别力上限钉在 `Weisfeiler Lehman` 测试上 |
| 7 | 消息传递范式 | `MPNN` 用 `message function`、`update function`、`readout` 统一分子建模 |
| 8 | 异质与关系 | `R-GCN` 为每种关系留参数，`meta-path` 描述类型语义路径 |
| 9 | 深层化病理 | `oversmoothing` 抹平节点，`over-squashing` 挤扁远端信息 |
| 10 | 图 Transformer | `graph transformer` 用全局注意力绕开局部瓶颈，需 `positional encoding` 注入拓扑 |
| 11 | GraphRAG | `GraphRAG` 先建实体图再做 `query-focused summarization` |
| 12 | 评测与工程 | `link prediction` 看 `negative sampling`，`PyTorch Geometric` 与 `Deep Graph Library` 落地 |

## 三层读法：范式、病理、系统

`message passing`、`message passing neural network`、`message function`、`update function`、`readout`、`aggregation`、`propagation`、`node embedding`、`representation learning` 是范式层，回答「图学习统一在做什么」。`ChebNet`、`GCN`、`GraphSAGE`、`GAT`、`GIN`、`R-GCN`、`APPNP`、`graph transformer` 是模型层，回答「同一范式有哪些取舍」。

`oversmoothing`、`over-smoothing`、`over-squashing`、`bottleneck`、`long-range dependency`、`residual connection` 是病理层，回答「为什么做不深、学不到远处」。`neighbor sampling`、`importance sampling`、`GraphSAINT`、`Cluster-GCN`、`graph partition`、`distributed training`、`sparse matrix multiplication` 是系统层，回答「大图怎么装得下、算得动」。

四层不能互相替代：表达力再强，`over-squashing` 让远端信息挤不进来也学不到长程依赖；采样再快，任务设定选错、`data split` 泄漏，榜单再高也不是真本事。综合报告口径建议按「先定任务与设定、再上基线、再谈规模与深度、最后选框架」推进。

## 一个可验收的出口

读完十二关，出口标准不是记住某个缩写，而是能对着一个真实图学习需求回答四句话：任务是哪一类，`node classification`、`graph classification` 还是 `link prediction`，是 `transductive learning` 还是 `inductive learning`；基线为什么选 `GCN`，什么时候该换成 `GAT` 或 `GIN`，依据是不是 `expressive power` 与边权重需求；图多大、要不要 `neighbor sampling` 或 `graph partition`，`fanout` 与采样随机性怎么进复现；深度止于何处，`oversmoothing` 与 `over-squashing` 各自用什么手段顶住。

对做工程的人还要多一句：如果第一句答不出来，后面所有模型堆叠都只是把基准换成更复杂的名字。这一句答不出来，后面三句答得再完整也算没过。