[English](moe-routing-thoughts.md) | 中文

# 关于 MoE 路由负载均衡的一些想法

*2026 年 12 月*

MoE 架构最常遇到的问题是路由不均衡，它会带来三个后果：

- **算力浪费。** 负载低的专家所在的 GPU 空闲，专家并行时整体速度被最忙的专家拖慢。
- **专家训练不均。** 有的专家过度训练，有的训练不足。
- **token 被丢弃。** 传统做法给每个专家设定 token 容量，超出容量的 token 直接丢弃，路由越不均衡，丢弃率越高。

本文先介绍两种常用的无辅助 loss 均衡方法，DeepSeek-V3 的 sign 更新和 Kimi K3 的 Quantile Balancing（QB）；再介绍一个带动量的变体；最后谈谈负载均衡和训练质量之间的关系。

## 路由与无辅助 loss 均衡

路由的过程是：取 token 在上一层的隐状态，乘以一个线性层，经过激活函数（如 sigmoid）得到每个专家的亲和度 s，再加上每个专家的 bias b，取 s + b 最大的 K 个专家做后续的 MLP 计算。bias 只决定选哪些专家，各专家输出的混合权重仍然用不加 bias 的亲和度。

早期的做法是把负载均衡写成惩罚项，乘以一个超参数加进 loss。这个超参数很难取：太小起不到均衡作用，太大又会干扰训练目标。DeepSeek 的 Wang et al. 2024 提出了无辅助 loss 的均衡方法，DeepSeek-V3 在大规模训练中采用了它。核心思想是把路由分成两部分：

- **路由线性层**：参与反向传播，输出经过激活后就是亲和度；
- **bias**：不参与反向传播，每一步根据负载统计更新。

Han & Zhong 的理论分析把这个过程看作求解分配问题的原始–对偶方法：bias 就是负载约束的拉格朗日乘子，"理想负载 − 当前负载"就是 bias 的更新方向（负载不足的专家 bias 应该增大）。按这个视角，调节 bias 就是在负载均衡的约束下，最大化所有 token 的亲和度之和。

## 两种常用方法

### DeepSeek-V3：固定步长的 sign 更新

当一个专家的负载低于目标时，在它的 bias 上加一个固定值 γ；高于目标时减去 γ。DeepSeek-V3 用的是 γ = 0.001。

这里的步长需要权衡。每一步只能加或减 γ，所以 bias 无法停在理想值上，只能在附近来回震荡：γ 大，震荡就大；γ 小，收敛就慢。DeepSeek-V3 取了一个很小的 γ，代价是训练初期路由要很久才能达到均衡。

### Kimi K3：Quantile Balancing

设共有 N 个专家，每个 token 选 K 个，每一步有 M 个 token。对 token i，把它第 K+1 高的总分（亲和度 + bias）记为门槛 α_i；s_ij 是 token i 对专家 j 不加 bias 的亲和度。

token i 选中专家 j 的条件大致是 s_ij + b_j > α_i，也就是 b_j > α_i − s_ij。对专家 j 来说，这一步共有 M 个这样的值：

- 如果下一步的 b_j 取其中最大的一个，几乎所有 token 都会选中专家 j；
- 如果取最小的一个，几乎没有 token 会选中它；
- 我们希望 M 个 token 中有 MK/N 个选中它，所以 b_j 取这 M 个值里第 MK/N 小的那个，也就是 K/N 分位数。

所有专家的 bias 算出后再减去均值（top-K 只看相对大小，整体平移不改变选择）。Kimi 在多卡训练时，把各卡的统计合成直方图来估计这个分位数。

QB 不需要步长参数，收敛很快，但它是一步算出的近似：所有专家的 bias 同时改变，每个 token 的门槛也会跟着变，所以一般要几步才能真正均衡。在我的 [topic-order](https://github.com/wangyichengsh/topic-order) 实验里，每次切换数据主题后，QB 大约要 6 步才把 MaxVio 从 0.46 降到 0.15。

QB 的另一个特点是对单步数据分布很敏感：下一步的 bias 完全由这一步的数据决定。如果每一步的数据分布和总体分布差别很大、噪声很多，bias 的变化也会很大。在 topic-order 中，每一步只含一个主题时（blocked1），用 QB 的 MaxVio 一直在 0.55 左右，因为每一步的 bias 都是用上一步另一个主题的数据算出来的。

## 带动量的 bias 更新

从对偶的视角，可以把 bias 的更新看成对拉格朗日乘子做梯度上升，自然就可以加上动量。记归一化的负载偏差为

g_j = (目标负载 − 实际负载) / 目标负载，

更新规则为

v_j ← β·v_j + g_j，b_j ← b_j + η·v_j，然后 b 减去均值。

我实测 β = 0.7、η = 2e-3 的效果不错。这个方法和其他做法的关系：

- **β = 0 时就是线性更新。** 如果 g 在一段时间内基本不变，v 会累积到 g/(1−β)，所以长期等效步长是 η/(1−β)。按上面的取值，这个值约为 6.7e-3，正好等于我之前在 torchtitan 实验里用的线性修正系数。
- **它的作用是低通滤波。** 对持续存在的负载偏差，它的响应和步长 6.7e-3 的线性更新一样；对逐步来回变化的噪声（这一步偏高、下一步偏低），它的响应只有前者的 (1−β)/(1+β) ≈ 0.18 倍。所以它在后期能过滤掉一部分来自单步数据的噪声，bias 不会像 QB 那样每一步大幅变化。
- **和 sign 相比**，更新幅度和偏差大小成正比，能停在理想值附近，不会一直来回震荡；初期偏差大时，步长也比 γ = 0.001 大得多，所以收敛更快。


## 负载均衡和训练质量的关系

通常的看法是，负载越接近理想的均衡，越会损害模型能力，所以 DeepSeek-V3 一开始采用了比较保守的更新办法。

我的看法是，负载均衡本身不是损害模型能力的主因，更值得关注的是每一步训练数据的构成。topic-order 实验提供了几条证据：

- 每一步只含一个主题，会让所有主题的验证 loss 变差约 0.16；每一步混入 8 个以上主题，差距就基本消失。
- 同样的现象在 dense 模型上也出现了，差距约 0.19。所以这不是 MoE 特有的问题，更可能来自单主题 batch 的梯度噪声。
- 路由的均衡程度和 loss 关系不大：每步换主题和每 20 步换主题时，MaxVio 相差 3 倍以上，loss 却一样；线性更新把 MaxVio 降到 sign 的一半左右，loss 也没有变化；把 QB 的 bias 改为 16 步滑动平均，同样没有缩小差距。

我原本猜测，"每一步数据不均衡 + 每一步强制均衡"会迫使专家训练本不属于自己的 token。但 topic-order 的结果并不支持这一点：均衡改为跨步平均后差距没有缩小，专家按主题分工的程度也没有变化。这个机制可能存在，但目前没有证据。

由此可以得到一个更稳妥的推论：**不管是 MoE 还是 dense，mid-train 和后训练也应该在每一步混入一定比例的、和预训练分布相近的通用数据**，而不是整步只用数学或代码数据。很多模型在数学和代码后训练之后，表达和写作能力会退化，这可能和每一步的数据过于单一有关。不过 dense 模型做领域微调同样会遗忘，所以不能把它单独归因于 MoE 的负载均衡。


## 参考文献

- Wang et al. 2024, [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664), arXiv:2408.15664
- DeepSeek-AI 2024, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437), arXiv:2412.19437
- Han & Zhong 2025, [A Theoretical Framework for Auxiliary-Loss-Free Load Balancing of Sparse Mixture-of-Experts in Large-Scale AI Models](https://arxiv.org/abs/2512.03915), arXiv:2512.03915
- Quantile Balancing, [arXiv:2609.28053](https://arxiv.org/abs/2609.28053)
- Kimi Team 2026, Kimi K3 Technical Report
- Arcee 2026, [Arcee Trinity Large Technical Report](https://arxiv.org/abs/2602.17004), arXiv:2602.17004
- [topic-order](https://github.com/wangyichengsh/topic-order)：预训练语料的顺序会影响预训练质量吗？
