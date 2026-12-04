# 微调：让模型真正有用

这个文件夹讲的是怎么把一个预训练好的语言模型改造成能做特定任务的模型。预训练教会模型语言，微调教会它帮上忙。

## 内容

| 文件 | 主题 |
|---|---|
| [01_what_is_finetuning.md](01_what_is_finetuning.md) | 基本概念。为什么要微调。三种方式：全量、LoRA、QLoRA。 |
| [02_lora_explained.md](02_lora_explained.md) | 深入 LoRA。低秩分解。用简单的话讲清数学。 |
| [03_qlora_explained.md](03_qlora_explained.md) | QLoRA。量化加 LoRA，笔记本上也能跑。 |
| [04_data_preparation.md](04_data_preparation.md) | 指令微调的数据怎么整理。对话模板。 |
| [05_full_finetune.md](05_full_finetune.md) | 全量微调。什么时候用，什么时候别用。 |
| [06_dpo_explained.md](06_dpo_explained.md) | DPO。不用强化学习的偏好优化。 |
| [07_prompt_vs_finetune.md](07_prompt_vs_finetune.md) | 什么时候写提示词就够，什么时候该微调。 |

## Notebook

[`notebooks/lora_finetune.ipynb`](notebooks/lora_finetune.ipynb)：一个能直接运行的 notebook，用 LoRA 在一个玩具级指令数据集上微调小模型，一张消费级显卡就能跑。

> 📌 **中文版注：**notebook 里的注释暂时保留英文原文。

## 阅读顺序

先看 01 了解全貌。再看 02 弄懂 LoRA，现在几乎所有人都在用它。03 加上量化，显存更小的卡也能跑。04 讲怎么准备数据。05 讲全量微调。06 讲 DPO，它是 RLHF 的简化替代方案。07 帮你判断自己的场景该写提示词还是该微调。

---

**上一章：**[第 11 章：术语表](../chapters/11_glossary.md)　**返回：**[首页](../README.md)

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
