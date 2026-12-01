### Hi, I'm [your name] 👋

[One line about yourself, e.g. "I work on LLM pretraining and post-training."]

I write about pretraining and run small, reproducible experiments to check the ideas.

**Writing**

| Post | Languages |
| --- | --- |
| Some thoughts on pretraining: what pretraining prepares for post-training, CE loss vs. benchmarks, and how to judge data recipes and architectures | [English](posts/pretraining-thoughts.md) · [中文](posts/pretraining-thoughts.zh-CN.md) |

**Experiments**

| Repository | Finding |
| --- | --- |
| [topic-order](https://github.com/wangyichengsh/topic-order) | Single-topic batches make every topic's validation loss worse by about 0.16. What matters is how many topics each step mixes, not the order; 8+ topics per step removes the effect. |

---

### 你好，我是【你的名字】

【一句话介绍自己】

我写一些关于预训练的想法，并用小规模、可复现的实验来检验它们。

**文章**

| 文章 | 语言 |
| --- | --- |
| 关于预训练的一些想法：预训练为后训练准备了什么，CE loss 与 benchmark 怎么选，如何判断数据配方和架构的优劣 | [中文](posts/pretraining-thoughts.zh-CN.md) · [English](posts/pretraining-thoughts.md) |

**实验**

| 仓库 | 结论 |
| --- | --- |
| [topic-order](https://github.com/wangyichengsh/topic-order) | 每个 batch 只含一个主题会让所有主题的验证 loss 变差约 0.16；关键不在顺序，而在每一步混了几个主题，每步混入 8 个以上主题即可消除。 |
