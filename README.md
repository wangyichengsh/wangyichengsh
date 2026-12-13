### Hi, I'm Yicheng Wang 👋


I write about LLM training and run small, reproducible experiments to check the ideas.

**Writing**

| Post | Languages |
| --- | --- |
| Some thoughts on pretraining: what pretraining prepares for post-training, CE loss vs. benchmarks, and how to judge data recipes and architectures | [English](posts/pretraining-thoughts.md) · [中文](posts/pretraining-thoughts.zh-CN.md) |
| Some thoughts on MoE routing: sign vs. Quantile Balancing, a momentum bias update, and why per-step data mix matters more than balance itself | [English](posts/moe-routing-thoughts.md) · [中文](posts/moe-routing-thoughts.zh-CN.md) |

**Experiments**

| Repository | Finding |
| --- | --- |
| [topic-order](https://github.com/wangyichengsh/topic-order) | Single-topic batches make every topic's validation loss worse by about 0.16. What matters is how many topics each step mixes, not the order; 8+ topics per step removes the effect. |
| [dpo-ignition](https://github.com/wangyichengsh/dpo-ignition) | DPO instead of SFT as the cold start before RL: positives are sampled from the model itself with a hint, then trained without it. Trained only on isomorphic variants, a rank-32 LoRA on R1-Distill-Qwen-14B solved 2 of the 6 AIME 2024 problems the base model never got right in 32 samples. |
| [Knowledge-Tree-Framework](https://github.com/wangyichengsh/Knowledge-Tree-Framework) | Retrieval for SWE-bench code repair: BM25 finds seed functions, same-class and call-graph neighbours are ranked above lexical matches, and LLM-written behaviour summaries let bug-report wording reach the right code (oracle function rank 369 → 28). |
