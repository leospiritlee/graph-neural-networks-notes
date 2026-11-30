# 第4章 把图做大：采样、子图与图划分

**一句话**：大图训练的首要约束是显存与吞吐，`neighbor sampling` 压扇出、`GraphSAINT` 采子图、`Cluster-GCN` 靠 `graph partition` 分批，三者都是用精度换规模。

**为什么需要它**：全图前向要把整张 `adjacency matrix` 与全部 `node embedding` 放进显存，几亿边的图根本装不下。mini-batch 训练在图上也不像在图像上那样天然——取一批节点，它们的邻居、邻居的邻居会指数级展开，批次迅速膨胀成全图。采样因此不是优化技巧，而是能否训练的门槛。

**核心结构**：四条路线并存。`neighbor sampling` / `neighborhood sampling` 在每层抽固定邻居，是 `graphsage` 的默认配套。`importance sampling` 路线以 `fastgcn` 为代表，对节点而非邻居采样，按重要性加权降低方差。`graphsaint` 反过来做 `subgraph sampling`，每次在小子图上完整前向，避免邻居展开。`Cluster-GCN` 先对图聚类，把强连通子图分批训练，靠 `graph partition` 兼顾效率与梯度质量。

**关键设计**：采样引入随机性，同一节点每次看到的邻居不同，这既是正则也有方差。`fanout` 是核心旋钮：越小越快、覆盖越稀。`sparse matrix multiplication` 与邻居采样决定吞吐，瓶颈常在访存而非浮点。`distributed training` 用切分与通信解决单机放不下的问题，图划分质量直接决定跨机通信量。

**拆解**：
### 1. 邻居采样的常数化
每层固定抽 k 个邻居，一层展开 k、两层 k²，本应指数增长，但固定 `fanout` 把它压成每节点常数级。代价是远处信息只能靠抽样近似，方差上升。
### 2. 节点采样与重要性权重
`fastgcn` 按概率采节点并做重要性加权，避免逐层邻居展开。它的收益是方差可控，难点是概率设计不当会让估计偏向高度数节点。
### 3. 子图采样的取舍
`graphsaint` 每次取一个子图做完整前向，保留子图内的局部结构；但跨子图边被割裂，需要专门设计才能少丢信息。子图大小是新的权衡旋钮。
### 4. 图划分与分布式
`Cluster-GCN` 用 `graph partition` 把社区结构强的节点放一起，减少批内无效边。上了 `distributed training`，划分还决定机器间通信量，图算法与系统必须一起设计。

**今天怎么做**：先估图的边数与度数分布。中等规模用 `neighbor sampling` 起步；度数极不均衡时比较 `importance sampling`；显存吃紧就试 `graphsaint` 或 `Cluster-GCN`。把采样种子记录下来，保证实验可复现。

<div class="chapend" markdown="1">

**容易误解的地方**：以为采样只是加速、不影响结果。采样改变信息覆盖与梯度方差，是模型的一部分，必须进消融实验。

**记住这一句**：采样不是加速技巧，是用精度换规模的显式契约。

</div>
