# 第2章 从谱域到 GCN：一次成功的降维简化

**一句话**：`graph convolutional network` 把谱域卷积从稠密 `eigen decomposition` 一路简化到「一次 `normalized adjacency` 乘向量」，成为事实基线不是因为最强，而是因为表达力、速度与实现难度取得了平衡。

**为什么需要它**：最早的严谨定义来自谱图理论：对 `Laplacian matrix` 做特征分解，卷积可以定义在谱域。代价是稠密矩阵乘法，计算与存储都不可扩展，节点一多就崩。工程需要一条不做特征分解、只靠局部递推的路线。

**核心结构**：`ChebNet` 用切比雪夫多项式把谱域卷积近似为 k 阶局部递推，避开 `eigen decomposition`，复杂度随边数线性增长。`GCN` 把切比雪夫展开截断到一阶，配合重归一化技巧，得到每层只做一次稀疏矩阵乘的极简形式。`simplifying graph convolutional networks` 进一步去掉层间非线性，把模型压成线性传播加一个分类器，说明很多任务里传播本身比非线性更关键。

**关键设计**：重归一化给邻接矩阵加 `self-loop` 再做对称归一化，既避免度数特别大的节点支配，也防止自信息在深层丢失。`APPNP` 走另一条路——`Predict then Propagate`：先接一个分类器做预测，再用 `personalized pagerank` 传播多步，把预测与传播解耦，深层传播不再导致过平滑。

**拆解**：
### 1. 谱域的代价
`graph laplacian` 的特征分解给出理论干净的卷积定义，但结果是稠密矩阵。对大图，光是存下特征向量就不现实，谱方法止步于小图。
### 2. 切比雪夫的局部化
`chebnet` 用 k 阶多项式近似谱滤波器，把全局卷积变成 k 跳邻域内的递推，只需 `adjacency matrix` 的幂次作用，稀疏性得以保留。
### 3. 一阶截断的工程红利
`gcn` 把 k 截到 1，每层一次稀疏乘向量。`sgc` 更彻底地移除隐藏层非线性，证明在不少设定下表示质量并未显著下降，而速度大幅提升。
### 4. 低通滤波的双面性
`GCN` 本质是 `low-pass filter`，每层都在做邻域平均，高频细节被逐步抹平。这既让它对噪声稳健，也埋下 `oversmoothing` 的种子——优点与限制同源。

**今天怎么做**：默认从 `gcn` 起步；若图很大且标签稀疏，试 `fast graph representation learning` 一类的预传播或 `simplifying graph convolutional networks`，先拿到便宜可信的参照，再决定要不要复杂化。

<div class="chapend" markdown="1">

**容易误解的地方**：以为 `GCN` 是谱方法的「正确实现」。它是激进的一阶近似，工程友好才是它流行的主因，不是理论最优。

**记住这一句**：从 `eigen decomposition` 到一次稀疏乘，图卷积的胜利是简化的胜利。

</div>
