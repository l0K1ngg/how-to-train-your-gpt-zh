# RoPE：旋转位置编码

## 是什么

RoPE 是一种告诉语言模型每个词在句子里**哪个位置**的方法。没有它，模型一次看到所有词，却不知道谁先谁后。RoPE 给每个词转一个小角度来标记位置：句首的词转得少，越往后的词转得越多。模型看两个词各转了多少，就能算出它们相隔多远。

## 用在哪里

RoPE 在注意力层里面。具体来说，它作用在 query 和 key 向量上，时机是在算点积之前。这个点积决定两个词之间该给多少注意力。

```
输入 token
  → 嵌入（词的意思）
    → 注意力（RoPE 在这里起作用）
      → Transformer 块的输出
```

## 为什么用它

在 RoPE 之前，人们用别的办法标记位置。有的把位置编号直接加到词向量上，有的让模型自己从头学位置。两种都能用，但都有局限：学出来的位置处理不了比训练时更长的句子；直接加位置编号又不能很好地表达词与词之间的相对距离。

RoPE 把这两个问题都解决了。它能精确表达相对距离：第 5 个词和第 7 个词永远相隔两步，不管它们是在一段话的开头还是中间。而且即使模型是在短句上训练的，RoPE 也能处理任意长度的句子。所以 LLaMA、Mistral、Qwen 都用 RoPE。

> 📌 **中文版注：**"任意长度"说得太满了。RoPE 本身对超出训练长度的位置外推效果并不好，直接拿来处理长得多的文本，效果会明显下降。现在的长上下文模型一般要配合位置插值、NTK 缩放、YaRN 等方法，再加长文本继续训练，才能把上下文拉长。

## 什么时候发明的

RoPE 在 2021 年由一个研究团队在一篇叫 RoFormer 的论文里提出。它花了几年才流行起来，但到 2023 年，所有主流开源语言模型都换成了 RoPE。

> 📌 **中文版注：**RoPE 的提出者是国内研究者苏剑林（追一科技），最早发表在他的博客「科学空间」上，随后才整理成 RoFormer 论文。想看原汁原味的中文推导，可以搜他的《Transformer 升级之路》系列文章。

## 用简单的话说它怎么工作

想象一个只有一根指针的钟。位置 0 时指针朝正上方，位置 1 时转一点，位置 2 时再多转一点，每个位置都有自己独特的角度。模型把这些角度预先算成 cos 和 sin 值存起来，训练时就不用再算。

现在每个词都有一对"秘密数字"。RoPE 把这对数字按该位置的角度转一下。转完之后，挨得近的两个词转的角度差不多，离得远的两个词角度差很多。注意力计算 query 和 key 的点积时，结果取决于它们相隔多远，而不是它们各自的绝对位置。

## 一个小代码例子

```python
import torch
import math

# 给一个只有 4 维的小模型设置 RoPE
d_model = 4
max_seq_len = 16
theta = 10000.0

dim_indices = torch.arange(0, d_model, 2).float()
inv_freq = 1.0 / (theta ** (dim_indices / d_model))
positions = torch.arange(max_seq_len).float()
freqs = torch.outer(positions, inv_freq)
emb = freqs.repeat_interleave(2, dim=-1)

cos_cached = emb.cos()
sin_cached = emb.sin()

# 假设这是位置 0 上某个词的 query 向量
q = torch.tensor([0.8, 0.3, -0.5, 0.2])

seq_len = 4
cos = cos_cached[:seq_len]
sin = sin_cached[:seq_len]

# 按位置 0 的角度旋转
rotated = q * cos[0] + torch.tensor([-0.3, 0.8, -0.2, -0.5]) * sin[0]
print(f"Position 0: {rotated.tolist()}")

# 按位置 2 的角度旋转
rotated = q * cos[2] + torch.tensor([-0.3, 0.8, -0.2, -0.5]) * sin[2]
print(f"Position 2: {rotated.tolist()}")

print()
print("Same word at different positions gets different rotations.")
print("The model uses this difference to understand word order.")
```

> 📌 **中文版注：**代码里写死的 `[-0.3, 0.8, -0.2, -0.5]` 是把 q 每两维一组做"旋转半圈"（`(a, b) → (-b, a)`）的结果，正式实现里一般写成一个 `rotate_half` 函数。

## 要记住的

RoPE 旋转向量，旋转角度由位置决定。两个旋转后的向量做点积，结果只取决于它们相隔多远。这正是注意力应该关心的：不是词在哪儿，而是词和词之间隔多远。

RoPE 是免费的：没有要学习的参数，不占额外内存，也不拖慢速度。它适用于任意长度的序列，每个现代语言模型都在用。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
