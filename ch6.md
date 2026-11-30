# 第6章 GIN：表达力的天花板在哪里

**一句话**：`graph isomorphism network` 把图神经网络的判别能力上限钉在 `Weisfeiler Lehman` 图同构测试上，并给出达到这个上限所需的聚合条件。

**为什么需要它**：`GCN`、`graphsage`、`gat` 各说各好，但没人回答一个根本问题：这类模型最多能区分多复杂的图结构？如果两个不同结构的图被映射成相同表示，再多的层也救不回来。需要一个理论标尺来判断模型的表达力边界。

**核心结构**：`GIN` 证明消息传递模型的判别力不超过 `Weisfeiler Lehman` 测试。要让聚合器达到这个上限，聚合函数必须是 `injective` 的——不同输入必须映射到不同输出。`sum aggregation` 配合 `multi-layer perceptron` 满足这一条件，而 `mean aggregation` 与 `max aggregation` 会丢失重数或分布信息，在某些结构上失效。这就是 `GIN` 用求和而非均值的原因。

**关键设计**：`expressive power` 的论证把「模型够不够强」变成「聚合函数是否单射」的可判定问题。语料中 `Weisfeiler Lehman` 也写作 `weisfeiler-lehman`，两者同指。实践中还要配合 `jumping knowledge` 把不同层的表示拼接，让浅层的局部结构与深层的全局结构都被保留。

**拆解**：
### 1. WL 测试作为标尺
`Weisfeiler Lehman` 通过迭代重标记节点来区分图结构，是消息传递表达力的参照系。模型达不到它，说明聚合丢了信息；达到它，也不能区分所有非同构图——这是理论上限而非万能。
### 2. 单射与聚合函数
`injective` 要求聚合不碰撞。`sum aggregation` 能保留邻居特征的计数，`mean aggregation` 把「三个邻居」与「三十个同特征邻居」压成一样，`max aggregation` 只留最大值，都会丢信息。
### 3. MLP 的作用
`multi-layer perceptron` 作用在聚合结果上，把单射的聚合映射进一步变换。少了它，求和聚合的表达力仍受限；有了它，`GIN` 才能达到 WL 上限。
### 4. 理论边界的工程含义
表达力高不等于泛化好。`graph classification` 上 `GIN` 常有优势，但分子 `molecular property prediction` 等任务还要看特征质量与数据量，理论上限只是必要条件。

**今天怎么做**：做图级分类、且怀疑结构差异是关键时，用 `gin` 与 `gcn` 对照；若两者分数接近，说明任务不依赖 WL 级别的判别力，直接用更便宜的基线。

<div class="chapend" markdown="1">

**容易误解的地方**：以为 `GIN` 是「最强模型」。它只是在消息传递类里达到 WL 上限，仍受 WL 测试自身局限，且不一定带来下游任务最优。

**记住这一句**：表达力的上限由聚合是否单射决定，达到上限也不等于任务最优。

</div>
