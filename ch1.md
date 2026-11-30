# 第1章 图没有网格：非欧结构与 message passing 统一视角

**一句话**：图学习要学的是一种对节点重排不敏感、又能利用边结构的映射，`message passing` 用「邻居聚合」这一个动作统一了几乎所有现代 `graph neural network`。

**为什么需要它**：图像有规则网格，卷积核在固定邻域滑动；文本有线性顺序，注意力沿位置展开。图两者都不是——节点数可变、度数可变、邻居无顺序、无全局坐标。你无法把一张引文网络直接塞进卷积层。先认清这件事，才不会把为网格设计的直觉硬套到图上。综合报告口径的判断是：设定错比模型错代价更大，动手前先分清 `node classification`、`graph classification` 与 `link prediction` 三类任务，以及 `transductive learning` 与 `inductive learning` 两种设定。

**核心结构**：一张图由节点集合与边集合构成，节点带特征，边可带类型。每个节点维护一个 `node embedding`，初始通常就是自身特征。一层图卷积做三件事：从邻居收集特征（`aggregation`）、与自身特征合并、经非线性变换产出新表示。堆叠多层后，一个节点的表示融合了多跳邻居信息。这套抽象就是 `message passing framework`，它把十几种模型放进同一套语言里描述。

**关键设计**：不变量是排列不变性——重排邻居顺序，聚合结果应不变。因此聚合函数必须是对称的：`mean aggregation`、`sum aggregation`、`max aggregation` 都满足，`message function` 与 `update function` 的具体形式则可换。`self-loop` 让节点保留自身信息，避免深层里被邻居淹没。`graph readout` 负责把节点表示汇成整图表示，是图级任务的出口。

**拆解**：
### 1. 从网格到非欧
规则网格的局部性由空间坐标保证，图的局部性由边保证。`graph convolution` 因此不是空间卷积的搬运，而是定义在拓扑邻域上的聚合。语料中 `Spectral Networks` 从谱域给出最早严谨定义，其后的模型都在简化这份复杂性。
### 2. 三类任务决定出口
`node classification` 给每个节点打标签，`graph classification` 给整张图一个标签，`link prediction` 判断两点是否有边。任务不同，损失与读出头都不同，不能拿一个头通吃。
### 3. 两种设定决定泛化
`transductive learning` 测试节点训练时可见，`inductive learning` 要求泛化到新节点或新图。前者能用全图结构，后者必须学一个可迁移的聚合器。
### 4. 范式统一的意义
`message passing` 的价值不在于它最强，而在于它给出共同语言：`GCN`、`graphsage`、`gat`、`gin` 的差异被归结为聚合与权重的差异，比较与组合才有依据。

**今天怎么做**：拿到一张图先写三行说明——任务属于哪一类、设定是直推还是归纳、节点与边各带什么特征。选 `gcn` 作基线，用已有的 `benchmark` 与 `data split` 对齐口径，再谈换模型。

<div class="chapend" markdown="1">

**容易误解的地方**：以为图学习就是「把卷积换成邻接矩阵」。真正的核心是排列不变的聚合，以及任务设定先于模型选择。

**记住这一句**：图没有网格，但消息可以传递；先定任务与设定，再谈模型。

</div>
