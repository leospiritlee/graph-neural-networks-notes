# 第7章 MPNN：把消息传递写成通用框架

**一句话**：`message passing neural network` 把图上的计算抽象成 `message function`、`update function` 与 `readout` 三件套，确立了整个领域的共同语言。

**为什么需要它**：到 `MPNN` 之前，每个模型都有自己的记号系统，比较与复用都很困难。需要一个足够 general 的框架，能把不同模型描述成「同一骨架的不同填法」，并给出一个成熟的应用场来验证这套抽象。

**核心结构**：`MPNN` 分消息、更新、读出三阶段。每一轮，`message function` 依据节点对的特征与边特征生成消息；对每个节点汇总邻居消息后，`update function` 结合自身状态更新表示；若干轮后，`readout` 把所有节点状态汇成整图表示。语料中的 `Neural Message Passing` 与 `MPNN framework` 都指这套范式，最初在 `quantum chemistry` 的 `molecular property prediction` 上确立——原子为节点、化学键为边。

**关键设计**：三件套分离让研究者可以只替换其中一件做 controlled 比较。`message function` 可简可繁，`readout` 决定图级任务怎么把所有节点汇总。`graph readout` 若设计不当，会抹掉任务需要的信息。这一框架的普适性在于：图像、文本之外的任何关系数据，只要能建成图，都能写进去。

**拆解**：
### 1. 三阶段的职责
消息阶段决定「传什么」，更新阶段决定「怎么吸收」，读出阶段决定「怎么汇总」。职责分离让模型可以模块化替换，也让分析哪个环节失效变得可能。
### 2. 分子建模的验证
`quantum chemistry` 任务里，节点是原子、边是化学键，`molecular property prediction` 给出整图标签。这个场景结构清晰、标签客观，成为验证消息传递范式的理想试验田。
### 3. 边特征的地位
`MPNN` 显式支持边特征，这比只看节点特征的模型更适合化学键带类型、关系带属性的场景。也是后续 `R-GCN` 一路关系建模的伏笔。
### 4. 框架的代价
通用框架不等于具体实现。真正决定效果的是三件套的具体形式与训练细节，框架只保证你能说清楚自己在做什么。

**今天怎么做**：写一个新模型时，先用 `message function` / `update function` / `readout` 三段话描述它，再看它和基线的差异落在哪一段。这样消融实验自然成型。

<div class="chapend" markdown="1">

**容易误解的地方**：以为 `MPNN` 是一个具体模型。它是框架，`gcn`、`gat`、`gin` 都能写进去；说「用了 MPNN」并没有说明用了什么聚合。

**记住这一句**：消息、更新、读出——三件套是所有图模型的共同语言。

</div>
