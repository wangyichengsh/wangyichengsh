English | [中文](pretraining-thoughts.zh-CN.md)

# Some thoughts on pretraining

*November 2026*

Most pretraining research turns on two variables, model architecture and data recipe, and judges them by CE loss and downstream benchmarks. This post tries to answer three questions: what pretraining actually prepares for post-training; when to look at CE loss and when at benchmarks; and how to judge architectures and data recipes cheaply.

## What pretraining is for

We can work backward from the limits of post-training. Take GRPO-style methods: a group of n samples needs at least one correct answer, so the theoretical threshold is a pass rate of 1/n. In my post-training experience, though, problems with an initial pass rate of 1/8 are hard to improve reliably, and only from 2/8 upward do they improve consistently. So I use a practical threshold of "pass rate ≥ 2/n".

Pretraining therefore decides how much correct reasoning the model keeps from its corpus, and RL with verifiable rewards mainly amplifies the correct signal that is already there.

How much of the corpus's reasoning pretraining can keep depends on three things: model size, data recipe, and model architecture. The sections below take them in turn, with a section on choosing metrics in between.

## Model size

Scaling laws say bigger is better, and size is the most direct way to raise what pretraining keeps. But cost, hardware and even the total amount of internet text cap the scale, so the usual question is either how big a model to train for a given amount of data, or how much data to train a given model on.

Chinchilla's 20:1 (training tokens : parameters) is the optimum for a dense model at a fixed training compute budget. Real training runs often go far beyond it because of inference cost: training a small model longer makes every deployed token cheaper. Small dense models are overtrained by ratios in the thousands; an 8B model trained on 15T tokens is about 1900:1.

For MoE, first say which parameters you divide by. Per total parameter, ratios stay near Chinchilla; per active parameter, they are in the 600–800 range:

| Model | Total params | Active params | Training tokens | Tokens : total | Tokens : active |
| --- | --- | --- | --- | --- | --- |
| [MAI-Base-2](https://magica.com/news/microsoft-completes-pretraining-mai-base-2) | 2.8T | 80B | 50T (about 18% visual data, [source](https://www.winzheng.com/en/article/microsoft-mai-base-2-moe-pretraining-2026)) | ≈18:1 | ≈625:1 |
| [Marin Mochi 535B-A23B](https://eu.36kr.com/zh/p/3954525263756422) | 535B | 23B | 18.75T (about 80% pretraining + 20% midtraining) | ≈35:1 | ≈815:1 |

MAI-Base-2 is a base model whose weights are not public; the earlier MAI-Thinking-1 was post-trained from MAI-Base-1. Marin's run is nicknamed the "Hero Run". In a similar situation, these two ratios are a reasonable reference for how far to overtrain at an acceptable cost.

## Choosing a metric: CE loss or benchmarks

In small-scale experiments, look at CE loss, ideally on the target domain or as the log-probability of reference answers. Look at benchmarks once the model is past the capability threshold.

The reason is that accuracy is a discontinuous metric. Schaeffer et al. 2023 showed that many "emergent" abilities are artifacts of the metric and become smooth under continuous metrics. Du et al. 2024 further found that downstream abilities appear when pretraining loss falls below a threshold, not when parameter count reaches one.

Three practical rules follow:

- Before loss reaches the threshold, benchmark accuracy sits near 0 and reflects only noise; do not use it to compare options.
- When comparing across tokenizers, convert CE to bits per byte, otherwise the numbers are not comparable.
- Past the threshold, benchmarks start to discriminate, and they track the ability you care about better than overall CE does.

## Data recipe

A data recipe answers this question: with architecture and scale fixed, which data sources, in what proportions, produce the most correct signal for the target benchmark or domain? There is no clear methodology for it yet, for two reasons. First, recipes are harder than architectures: their effect on downstream ability is much harder to extrapolate than their effect on overall loss, which I will look at through the "knapsack" view below. Second, most labs behind open models do not publish their data recipes, so research in this direction is inherently less transparent than architecture research.

**Phase transitions.** Take math: the common claim is that a model needs to reach about 2B parameters, and a certain amount of data, before it gets meaningful accuracy on GSM8K. Seen through benchmarks, then, capability depends on more than the recipe and does not grow linearly or evenly. Below some parameter threshold, tuning the recipe alone does almost nothing.

**The knapsack view.** Think of pretraining as packing knowledge into a knapsack: the set that ends up packed minimizes CE over the whole corpus, and model size sets the knapsack's capacity. Allen-Zhu & Li measured a knowledge capacity of about 2 bits per parameter in Physics of Language Models 3.3, which puts a number on the metaphor. Most benchmarks test whether the model has the relevant knowledge; when capacity is too small, every question is missing something and accuracy is 0. The hard part is that we cannot measure which knowledge a downstream task needs, or which parts of the corpus contain it.

The knapsack view also partly explains catastrophic forgetting during SFT: new data pushes out old knowledge. But that is not the whole story. Large models far from full capacity also forget, so distribution shift and gradient interference play a part too.

**Approximations.**

- Score the corpus for quality and sample the high-scoring parts.
- Midtrain only on data related to the target domain.
- Fit the relationship between mixture and loss on small proxy models and extrapolate, as in DoReMi, RegMix and Data Mixing Laws.

## Model architecture

With the recipe fixed, architectures can be compared by extrapolating a scaling ladder, which keeps the problem fairly tractable.

The method is to train several small models of the same architecture, fit a scaling curve to their final losses, and predict the loss at large scale. Before starting its 535B Hero Run, Marin built a four-rung ladder from 1.6B to 27.7B to predict the loss each training stage should reach; when the main run drifts from the prediction, problems with data, routing or the optimizer surface earlier ([source](https://eu.36kr.com/zh/p/3954525263756422)).

Some pitfalls:

- **Use a large enough TPP.** TPP (tokens per parameter) is the number of training tokens per parameter. At a TPP of 20 many architectures look the same; if the budget allows, the ladder's TPP should be close to the final model's.
- **Retune hyperparameters at every scale.** Retune the learning rate and the like at each scale, or use μP; otherwise you are comparing hyperparameters, not architectures.
- **Compare bits per byte when tokenizers differ.**

Looped architectures are a typical TPP-sensitive case. The long-standing problem with looped Transformers is that, for N times the pretraining compute, making the model N times larger usually beats looping it N times. [Loopie](https://arxiv.org/abs/2607.16051) (Gao et al. 2026) loops each layer several times before moving to the next and clearly beats a standard Transformer baseline at matched compute. A ladder with a small TPP can wrongly show no gain for such architectures; they only overtake non-looped ones at large TPP.

## Appendix: experiments

- [topic-order](https://github.com/wangyichengsh/topic-order): batches that each hold a single topic make validation loss worse on every topic, by about 0.16; the cause is not the order but how many topics each step mixes, and mixing 8 or more topics per step removes it.

## References

- Hoffmann et al. 2022, Training Compute-Optimal Large Language Models (Chinchilla), arXiv:2203.15556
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
- [MAI-Base-2 coverage (Magica)](https://magica.com/news/microsoft-completes-pretraining-mai-base-2)
- [Marin 535B-A23B coverage (36Kr, Chinese)](https://eu.36kr.com/zh/p/3954525263756422)
- [Marin Mochi 535B-A23B architecture card (Sebastian Raschka)](https://sebastianraschka.com/llm-architecture-gallery/models/marin-mochi-535b-a23b/)
