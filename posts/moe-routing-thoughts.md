English | [中文](moe-routing-thoughts.zh-CN.md)

# Some thoughts on MoE routing and load balancing

*December 2026*

The most common problem with MoE architectures is unbalanced routing. It has three consequences:

- **Wasted compute.** GPUs holding underused experts sit idle, and with expert parallelism the busiest expert sets the pace for everyone.
- **Uneven training.** Some experts are overtrained and others undertrained.
- **Dropped tokens.** The traditional approach gives each expert a token capacity and drops tokens beyond it, so the more unbalanced the routing, the more tokens are dropped.

This post covers two common auxiliary-loss-free balancing methods, DeepSeek-V3's sign update and Kimi K3's Quantile Balancing (QB), then a variant with momentum, and ends with some thoughts on how load balancing relates to training quality.

## Routing and auxiliary-loss-free balancing

Routing works like this: take a token's hidden state from the previous layer, multiply it by a linear layer, apply an activation (such as sigmoid) to get each expert's affinity s, add each expert's bias b, and send the token to the K experts with the highest s + b for the MLP computation that follows. The bias only decides which experts are chosen; the weights used to mix the experts' outputs still come from the affinities without bias.

Early methods added load balance to the loss as a penalty term scaled by a hyperparameter. That hyperparameter is hard to set: too small and it does not balance anything, too large and it interferes with the training objective. Wang et al. 2024 at DeepSeek proposed auxiliary-loss-free balancing, which DeepSeek-V3 adopted at scale. The core idea is to split routing into two parts:

- **The router's linear layer** is trained by backpropagation; its output after the activation is the affinity.
- **The bias** is not trained by backpropagation; it is updated every step from load statistics.

Han & Zhong's theoretical analysis treats this as a primal–dual method for an assignment problem: the biases are the Lagrange multipliers of the load constraints, and "target load − current load" is the direction of the bias update (an underloaded expert's bias should go up). From this angle, adjusting the biases maximizes the total affinity over all tokens subject to balanced load.

## Two common methods

### DeepSeek-V3: fixed-step sign update

When an expert's load is below target, add a fixed amount γ to its bias; when above, subtract γ. DeepSeek-V3 uses γ = 0.001.

The step size is a trade-off. Each step can only move the bias by ±γ, so it never settles on the ideal value and keeps oscillating around it: a large γ oscillates more, a small γ converges more slowly. DeepSeek-V3 uses a small γ, at the cost of routing taking a long time to balance early in training.

### Kimi K3: Quantile Balancing

Let there be N experts, K chosen per token, and M tokens per step. For token i, let α_i be its (K+1)-th highest total score (affinity + bias), and let s_ij be token i's affinity for expert j without bias.

Token i picks expert j roughly when s_ij + b_j > α_i, that is, when b_j > α_i − s_ij. For expert j, a step gives M such values:

- If the next step's b_j is the largest of them, almost every token picks expert j.
- If it is the smallest, almost no token picks it.
- We want MK/N of the M tokens to pick it, so b_j is set to the (MK/N)-th smallest of the M values, the K/N quantile.

After computing all the biases, subtract their mean (top-K only depends on differences, so a shift changes nothing). In multi-GPU training, Kimi estimates this quantile from a histogram combined across GPUs.

QB has no step size and converges fast, but it is a one-shot approximation: all experts' biases change at once, and so does every token's threshold, so it usually takes a few steps to actually balance. In my [topic-order](https://github.com/wangyichengsh/topic-order) experiment, after each switch of data topic, QB took about 6 steps to bring MaxVio from 0.46 down to 0.15.

QB is also very sensitive to the data in a single step, because the next step's bias is determined entirely by this step's data. If the data in each step differs a lot from the overall distribution and is noisy, the bias swings a lot too. In topic-order, when every step held a single topic (blocked1), MaxVio under QB stayed around 0.55, because every step's bias was computed on the previous step's different topic.

## A bias update with momentum

From the dual point of view, updating the bias is gradient ascent on Lagrange multipliers, so adding momentum is natural. Let the normalized load error be

g_j = (target load − actual load) / target load,

and update

v_j ← β·v_j + g_j, b_j ← b_j + η·v_j, then subtract the mean of b.

In my runs β = 0.7 and η = 2e-3 worked well. How this relates to the other methods:

- **With β = 0 it is a linear update.** When g stays roughly constant, v accumulates to g/(1−β), so the long-run effective step is η/(1−β). With the values above that is about 6.7e-3, exactly the linear coefficient I used in an earlier torchtitan experiment.
- **It acts as a low-pass filter.** To a persistent load error it responds like a linear update with step 6.7e-3; to noise that flips from step to step (high one step, low the next) its response is only (1−β)/(1+β) ≈ 0.18 of that. So later in training it filters out part of the per-step noise, and the bias does not swing every step the way QB's does.
- **Compared with sign**, the update is proportional to the size of the error, so it can settle near the ideal value instead of oscillating; early on, when errors are large, its step is much larger than γ = 0.001, so it converges faster.


## Load balancing and training quality

The usual view is that pushing load toward perfect balance hurts model quality, which is why DeepSeek-V3 started with a conservative update. 

My view is that load balancing itself is not the main thing that hurts model quality; what deserves more attention is the composition of the data in each training step. The topic-order experiment gives several pieces of evidence:

- When every step holds a single topic, validation loss on every topic gets worse by about 0.16; mixing 8 or more topics into each step removes the gap.
- The same thing happens in a dense model, with a gap of about 0.19. So it is not specific to MoE, and more likely comes from gradient noise in single-topic batches.
- How well routing is balanced has little to do with the loss: switching topic every step versus every 20 steps changes MaxVio by more than 3×, yet the loss is the same; a linear update halves MaxVio compared with sign, and the loss does not change; averaging QB's bias over 16 steps does not shrink the gap either.

I had guessed that "unbalanced data in each step + balance enforced in each step" forces experts to train on tokens that do not belong to them. The topic-order results do not support this: balancing across steps did not shrink the gap, and experts did not specialize by topic any more than before. The mechanism may exist, but there is no evidence for it yet.

A safer conclusion follows: **whether the model is MoE or dense, mid-training and post-training should also mix some general data, similar to the pretraining distribution, into every step**, rather than filling whole steps with math or code. Many models lose some of their expression and writing ability after math and code post-training, and overly uniform steps may be part of the reason. But dense models also forget during domain fine-tuning, so this cannot be attributed to MoE load balancing alone.

To test whether MoE suffers additional harm, one could fine-tune only on math or code and compare how much general-domain loss degrades under three settings: an MoE that keeps balancing, an MoE with frozen biases, and a dense model. Only if degradation is clearly larger with balancing on would "balancing forces experts to train on tokens that are not theirs" hold.

## References

- Wang et al. 2024, [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664), arXiv:2408.15664
- DeepSeek-AI 2024, [DeepSeek-V3 Technical Report](https://arxiv.org/abs/2412.19437), arXiv:2412.19437
- Han & Zhong 2025, [A Theoretical Framework for Auxiliary-Loss-Free Load Balancing of Sparse Mixture-of-Experts in Large-Scale AI Models](https://arxiv.org/abs/2512.03915), arXiv:2512.03915
- Quantile Balancing, [arXiv:2609.28053](https://arxiv.org/abs/2609.28053)
- Kimi Team 2026, Kimi K3 Technical Report
- Arcee 2026, [Arcee Trinity Large Technical Report](https://arxiv.org/abs/2602.17004), arXiv:2602.17004
- [topic-order](https://github.com/wangyichengsh/topic-order): Does the order of pretraining data affect model quality?
