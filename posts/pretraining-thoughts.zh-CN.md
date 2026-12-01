[English](pretraining-thoughts.md) | 中文

# 关于预训练的一些想法

*2026 年 11 月*

预训练研究大多围绕两个变量：模型架构和数据配方，衡量它们的手段通常是 CE loss 和下游 benchmark。本文想回答三个问题：预训练究竟为后训练准备了什么；什么场景该看 CE loss，什么场景该看 benchmark；怎样低成本地判断架构和配方的优劣。

## 预训练的目的

我们可以从后训练的局限为起点，来反推预训练的功能。以 GRPO 类方法为例：一组 n 个采样里必须至少有一个对的，所以理论门槛是 1/n。而我在后训练中的经验是，初始正确率 1/8 的题很难被稳定增强，2/8 以上才能比较稳定地增强，因此我把实用门槛记为"正确率 ≥ 2/n"。

所以，预训练决定模型能从语料中保留多少正确逻辑；基于可验证奖励的 RL 主要是放大这些已有的正确信号。

而预训练能保留原始语料逻辑的能力，取决于三个维度：模型大小、数据配方、模型架构。下文逐一讨论，并插入一节谈指标的选择。

## 模型大小

Scaling law 告诉我们模型越大越好，这也是提升预训练保留能力最直接的办法。但成本、硬件，甚至互联网数据的总量都会卡住规模，所以更常见的问题是：数据量给定时定模型大小，或者模型大小给定时定数据量。

Chinchilla 给出的 20:1（训练 token : 参数）是 dense 模型在固定训练算力下的最优点。实际训练常常远超这个比例，原因在推理成本：小模型多训一些，部署时每个 token 更便宜。dense 小模型的过训练比例可以上千，例如 8B 模型训 15T token，约 1900:1。

MoE 要先说清分母。按总参数算，比例仍在 Chinchilla 附近；按激活参数算，则在 600–800 量级：

| 模型 | 总参数 | 激活参数 | 训练 token | token : 总参 | token : 激活参 |
| --- | --- | --- | --- | --- | --- |
| [MAI-Base-2](https://magica.com/news/microsoft-completes-pretraining-mai-base-2) | 2.8T | 80B | 50T（约 18% 为视觉数据，[来源](https://www.winzheng.com/en/article/microsoft-mai-base-2-moe-pretraining-2026)） | ≈18:1 | ≈625:1 |
| [Marin Mochi 535B-A23B](https://eu.36kr.com/zh/p/3954525263756422) | 535B | 23B | 18.75T（约 80% 预训练 + 20% midtrain） | ≈35:1 | ≈815:1 |

MAI-Base-2 是基座模型，尚未公开权重；此前的 MAI-Thinking-1 是在 MAI-Base-1 上后训练得到的。Marin 的训练代号是"Hero Run"。遇到类似场景时，可以参考这两组配比，在可接受的成本内做过训练。

## 指标的选择：CE loss 还是 benchmark

小规模实验看 CE loss，最好是目标领域的 loss 或标准答案的 log-prob；模型越过能力阈值之后，再看 benchmark。

原因是准确率属于不连续指标。Schaeffer et al. 2023 指出，许多"涌现"其实是指标造成的假象，换成连续指标后曲线是平滑的。Du et al. 2024 进一步发现，下游能力的出现对应的是预训练 loss 跌破某个阈值，而不是参数量达到某个阈值。

由此可以得到三条做法：

- loss 还没到阈值时，benchmark 准确率停在 0 附近，只反映噪声，不能用来比较方案。
- 跨 tokenizer 比较时，CE 要换算成 bits-per-byte，否则不可比。
- 过了阈值以后 benchmark 才有区分度，这时它比总体 CE 更贴近你关心的能力。

## 数据配方

数据配方要回答的是：架构和规模给定时，放哪些数据源、怎么配比，才能让目标 benchmark 或领域产生最多的正确信号。这个问题目前没有一个明确的方法论，原因有二。第一是配方比架构难，配方对下游能力的影响比对总体 loss 的影响难外推得多，后续我会从背包视角来分析为何这个问题很难回答。第二个原因是大部分开源模型的实验室也并不会把自己的数据配方公布，导致这个方向的研究天然就比架构要更加不透明。

**相变现象。** 以数学为例，常见说法是模型要到 2B 左右、数据到一定量，才会在 GSM8K 上出现可观的正确率。这就导致在 benchmark 视角下，模型的能力并不是单纯和配方有关，且不是线性均匀增长的。参数量不越过某个门槛，只调配方几乎没有用。

**背包视角。** 把预训练想象成往背包里装知识点：最终装进去的组合使总体语料的 CE 最小，模型大小决定背包容量。Allen-Zhu & Li 在 Physics of Language Models 3.3 中测得约 2 bit/参数的知识容量，给这个比喻提供了定量支撑。大部分 benchmark 考的是模型是否具备相应知识点，容量太小时每道题都缺知识，正确率就是 0。难点在于，我们测不出下游任务需要哪些知识点，也不知道这些知识点在哪些语料里。

背包视角也能部分解释 SFT 时的灾难性遗忘：新数据挤占了旧知识的位置。但这不是全部原因，容量远未用满的大模型同样会遗忘，分布偏移和梯度干扰也在起作用。

**近似方法。**

- 对语料做质量打分，采样高分语料。
- 只取与目标领域相关的语料做 midtrain。
- 用小代理模型拟合"配比 → loss"的关系再外推，如 DoReMi、RegMix、Data Mixing Laws。

## 模型架构

配方固定时，架构之间的比较可以靠 scaling ladder 外推，相对可控。

做法是训练多个小规模的同架构模型，用各规模的最终 loss 拟合 scaling 曲线，预测大规模下的 loss。Marin 在 535B 的 Hero Run 开跑前搭了一个从 1.6B 到 27.7B 的四级 ladder，用来预测各训练阶段应达到的 loss；主训练曲线一旦偏离预测，就能更早排查数据、路由或优化器的问题（[来源](https://eu.36kr.com/zh/p/3954525263756422)）。

几个坑：

- **TPP 要够大。** TPP（tokens per parameter）指每个参数对应的训练 token 数。TPP 为 20 时很多架构看起来没有差别；预算允许时，ladder 的 TPP 应该接近最终模型的 TPP。
- **每个规模重调超参。** 学习率等超参要在每个规模上重新调，或者用 μP，否则比较的是超参而不是架构。
- **tokenizer 不同时比较 bits-per-byte。**

loop 架构是 TPP 敏感的典型例子。looped Transformer 长期面临的问题是：同样增加 N 倍预训练算力，把参数扩大 N 倍通常优于把模型循环 N 次。[Loopie](https://arxiv.org/abs/2607.16051)（Gao et al. 2026）采用 layer-loop（每层先循环若干次再进入下一层），在算力匹配的条件下明显超过了普通 Transformer 基线。小 TPP 的 ladder 容易将这类架构误判为没有收益，它们在大 TPP 下才反超非 loop 架构。

## 附录：实验

- [topic-order](https://github.com/wangyichengsh/topic-order)：每个 batch 只含一个主题会让所有主题的验证 loss 变差约 0.16，原因不在顺序，而在每一步混了几个主题；每步混入 8 个以上主题即可消除。

## 参考文献

- Hoffmann et al. 2022, Training Compute-Optimal Large Language Models（Chinchilla）, arXiv:2203.15556
- Schaeffer et al. 2023, Are Emergent Abilities of Large Language Models a Mirage?, arXiv:2304.15004
- Du et al. 2024, Understanding Emergent Abilities of Language Models from the Loss Perspective, arXiv:2403.15796
- Yue et al. 2025, Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?, arXiv:2504.13837
- Liu et al. 2025, ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in LLMs, arXiv:2505.24864
- Allen-Zhu & Li 2024, Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws, arXiv:2404.05405
- Liu et al. 2023, TinyGSM, arXiv:2312.09241
- Xie et al. 2023, DoReMi, arXiv:2305.10429
- Liu et al. 2024, RegMix, arXiv:2407.01492
- Ye et al. 2024, Data Mixing Laws, arXiv:2403.16952
- DeepSeek-AI 2024, DeepSeek-V3 Technical Report, arXiv:2412.19437
- Gao et al. 2026, [Loop the Loopies!](https://arxiv.org/abs/2607.16051), arXiv:2607.16051
- [MAI-Base-2 报道（Magica）](https://magica.com/news/microsoft-completes-pretraining-mai-base-2)
- [Marin 535B-A23B 报道（36氪）](https://eu.36kr.com/zh/p/3954525263756422)
- [Marin Mochi 535B-A23B 架构卡（Sebastian Raschka）](https://sebastianraschka.com/llm-architecture-gallery/models/marin-mochi-535b-a23b/)
