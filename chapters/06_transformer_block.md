# 第 6 章：Transformer 块

## 给 5 岁小孩的比方

一个 Transformer 块就像一个**三明治**：

```
RMSNorm         （整理输入，让它「干净」、大小合适）
  注意力         （肉：「和其他所有词聊聊，收集上下文」）
  + 残差         （跳跃连接：「原来的意思也留着」）
RMSNorm         （再整理一次）
  SwiGLU FFN    （芝士：「自己一个人想想刚才听到的东西」）
  + 残差         （跳跃连接：「保留已有的，再加上新的理解」）
```

每个现代大模型都是把 12 到 96 个这样的三明治一层层摞起来。

## 两个子层分别做什么

### 子层 1：注意力，「和所有人聊聊」

```
输入：  "The cat sat on the mat"
                            ^
对 token "mat"：看 "The"、"cat"、"sat"、"on"、"the"、"mat"
               判断："sat" 最相关（动词和主语）
                     "the" 第二相关（冠词和名词）
               把它们的意思混合成一个新的 "mat" 表示
```

### 子层 2：前馈网络，「自己私下想想」

```
注意力之后：每个 token 都有了带上下文的表示
接着是 FFN：用同一套权重，对**每个** token 单独处理
           （就像小组讨论完，自己回去整理笔记）

为什么需要它？注意力在 token **之间**混合信息。
             FFN 在每个 token **内部**处理信息。
             要深入理解，两者缺一不可。
```

### 注意力为什么不能包办一切？

常有人问：既然注意力能看所有 token，为什么还要 FFN？

**答**：注意力本质上是一种**线性**组合（对 value 加权求和），FFN 是**非线性**的（有激活函数）。没有 FFN，堆再多层注意力也只是更多的线性组合，并不比一层更强。正是 FFN 的非线性（SiLU 激活函数）赋予了 Transformer 逼近任意函数的能力。

```
注意力：output = Σ(attention_weights × values)    ← 线性组合
FFN：   output = W3(SiLU(W1 × x) × (W2 × x))     ← 非线性变换
```

> 📌 **中文版注**：严格说，注意力权重本身是经过 softmax 算出来的，softmax 是非线性的；但对 value 来说，注意力做的是加权求和。原文这里是为了说明 FFN 的作用而做的简化。

## 残差连接：「梯度高速公路」

### 它做了什么

```
没有残差：output = SubLayer(input)
有残差：  output = input + SubLayer(Norm(input))
```

### 为什么它这么关键：梯度消失问题

在一个没有残差的 12 层网络里，第 1 层收到的梯度信号是：

```
gradient_at_layer_1 = gradient_at_layer_12 × (weight_12 × weight_11 × ... × weight_2)
```

假如每个权重都是 0.5（训练初期很常见），那么：
```
gradient_at_layer_1 = gradient_at_layer_12 × 0.5^11
                    = gradient_at_layer_12 × 0.0005  ← 几乎是零！
```

也就是说，靠前的几层几乎收不到学习信号，一直保持随机，模型永远学不会。

**有了残差：**

```
有残差：output = input + SubLayer(input)
```

梯度现在有**两条**路：
1. 穿过子层：`∂(SubLayer) / ∂(input)`，可能很小
2. 走跳跃连接：`∂(input) / ∂(input) = 1.0`，永远正好是 1.0！

总梯度是 `1.0 + 一个小数`，永远不会消失。

**打个比方**：从 12 楼下到 1 楼。没有残差，你得走 11 段楼梯（每段楼梯 = 乘一次权重）。有了残差，就多了一根消防滑竿（跳跃连接）直通到底：不管子层干了什么，梯度都能瞬间流下去。

## Pre-Norm 还是 Post-Norm：一个关键的设计选择

| 方面 | Post-Norm（最初的论文） | Pre-Norm（现代做法） |
|---|---|---|
| 公式 | `Norm(x + SubLayer(x))` | `x + SubLayer(Norm(x))` |
| 训练稳定性 | 初期不稳定，学习率要小心调 | 从第一步就稳定 |
| 梯度流动 | 相加**之后**再归一化 | 残差这条路不做归一化 |
| 谁在用 | 最初的 Transformer（2017） | GPT-3、LLaMA、PaLM 及所有现代模型 |
| 深层网络 | 超过 12 层就容易失败 | 一百多层也能用 |

**Pre-Norm 为什么更好**：残差这条路（`+ x`）不做归一化，梯度能干干净净地流过去。Post-Norm 对输出做归一化，在深层网络里可能把梯度压扁。

## 现代的改进

| 组件 | 老做法 | 现代做法 | 好在哪 |
|---|---|---|---|
| 归一化 | LayerNorm | **RMSNorm** | 快 15%，效果一样，不需要减均值 |
| 激活函数 | ReLU/GELU | **SwiGLU** | 门控机制能学会该留下什么、该丢掉什么 |
| 归一化位置 | Post-Norm | **Pre-Norm** | 多深都能稳定训练 |

## RMSNorm 深入讲解

### LayerNorm 对比 RMSNorm

```
LayerNorm(x) = ((x - mean(x)) / std(x)) * γ + β
               ^^^^^^^^^^^^^^^^^^^^^^^^^^    ^^^^
               既平移又缩放                   可学习的平移和缩放

RMSNorm(x)  = (x / rms(x)) * γ
               ^^^^^^^^^^^^    ^^
               只缩放          只有可学习的缩放（没有平移，也不除以标准差）
```

RMSNorm 去掉了：
1. **减均值**（中心化）：实践发现没必要，还多费计算
2. **偏置参数 β**：实践发现没必要，残差连接会处理
3. **标准差**：改用 RMS（各元素平方的均值再开根号，算起来更简单）

结果：数学上更简单，快大约 15%，实际效果一样。

### 到底为什么要归一化？

不做归一化，注意力和 FFN 的输出可能会无限变大。经过 12 层以后，数值可能变成原来的 100 倍或 0.01 倍，导致数值不稳定。归一化让每一层的输出都保持在一致的尺度上。

## RMSNorm 代码

```python
import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    做什么：均方根层归一化（Root Mean Square Layer Normalization）。
    为什么：把每个 token 的表示归一化，让它的大小在 1.0 左右。
           防止数值在深层网络里越变越大或越变越小。

           谁在用：LLaMA 1/2/3、Mistral、Gemma、Qwen
    """

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        # 做什么：每个维度一个可学习的缩放系数
        # 为什么：强制 RMS=1 之后，模型可以学着放大重要的维度、
        #        压低不重要的维度。
        #        初始值是 1.0（一开始什么都不改变）。
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps  # 为什么：防止除以零

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 做什么：计算 1/sqrt(mean(x²))
        # 为什么：rsqrt 就是 1/sqrt，作为一个 CUDA 核函数一次算完，速度快。
        #        均值在最后一维（d_model）上求。
        #        keepdim=True 保留这个维度，方便广播。
        rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

        # 做什么：先归一化，再乘以可学习的缩放系数
        return x * rms * self.weight
```

## SwiGLU 代码

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """
    做什么：SwiGLU，带门控的 Swish 激活函数。
    为什么：「门」（乘号右边那部分）学会有选择地放行或拦住信息，
           就像一个水龙头。

           标准 FFN：  output = W2(ReLU(W1(x)))
           SwiGLU FFN：output = W3(SiLU(W1(x)) * (W2(x)))
                                   ^^^^^^^^      ^^^^^^
                                   值            门

           门和值相乘：门 ≈ 0，拦住信息；
                      门 ≈ 1，放行信息；
                      门 ≈ 0.5，放行一部分。

           正是这种门控机制让 SwiGLU 胜过 ReLU 和 GELU：
           模型能学会**在哪里**施加非线性。

           论文："GLU Variants Improve Transformer"（Shazeer，2020）
           谁在用：LLaMA 1/2/3、PaLM、Gemini
    """

    def __init__(self, d_model: int, expansion_factor: int = 4):
        super().__init__()

        # 做什么：隐藏层维度是输入/输出的 4 倍，先「扩张」再收缩
        # 为什么：扩张→处理→收缩，比维度不变的表达能力更强。
        #        768 → 3072 → 768，FFN 能学到复杂约 4 倍的规律。
        hidden_dim = expansion_factor * d_model

        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)   # 投影出「值」
        self.w2 = nn.Linear(d_model, hidden_dim, bias=False)   # 投影出「门」
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)   # 投影回去

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 做什么：SiLU(w1(x)) 是值，w2(x) 是门
        # 为什么：SiLU（也叫 Swish）= x * sigmoid(x)
        #        它是平滑的（不像 ReLU 在 0 处有个尖角），
        #        训练时梯度流动得更好。
        #        门和值逐元素相乘，有选择地放行信息。
        return self.w3(F.silu(self.w1(x)) * self.w2(x))
```

> 📌 **中文版注**：原文这里写的是「784 → 3072 → 784」，应为笔误，GPT-2 small 的维度是 768，已改正。另外，LLaMA 实际用的隐藏层维度约为 `8/3 × d_model`（这样参数量和普通 4 倍 FFN 持平），本书为了简单直接用了 4 倍。

## 完整的 Transformer 块代码

```python
import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    """
    做什么：一个完整的 Transformer 层（注意力 + FFN，都带残差）。
    为什么：把 N 个这样的块叠起来，就是一个深层语言模型。

           架构（Pre-Norm）：
           ┌─────────────────────────────────────┐
           │ x = x + Attention(RMSNorm(x), mask) │  ← 在 token **之间**混合信息
           │ x = x + SwiGLU(RMSNorm(x))          │  ← 在 token **内部**处理信息
           └─────────────────────────────────────┘

           每个子层：**先**归一化（pre-norm），再计算，
           最后把原来的输入**加**回来（残差连接）。

           没有残差：深层网络训练不动（梯度消失）
           没有 pre-norm：层数一多训练就不稳定
           没有 FFN：每个 token 没有非线性处理
           没有注意力：token 之间没法交换信息
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        super().__init__()

        # 做什么：第一次归一化，在注意力之前
        # 为什么：Pre-norm：输入干净、尺度合适 → 注意力计算稳定
        self.norm1 = RMSNorm(d_model)

        # 做什么：带 RoPE 和因果掩码的多头自注意力
        # 为什么：让 token 之间能「对话」的核心机制
        self.attention = MultiHeadAttention(d_model, num_heads, dropout)

        # 做什么：第二次归一化，在 FFN 之前
        # 为什么：FFN 需要归一化过的输入，各层表现才一致
        self.norm2 = RMSNorm(d_model)

        # 做什么：SwiGLU 前馈网络
        # 为什么：对每个 token 做非线性处理。没有它，
        #        叠再多层注意力也不比一层强。
        self.ffn = SwiGLU(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        前向计算：归一化 → 子层 → 加上残差。
        做两遍：一遍给注意力，一遍给 FFN。
        """

        # ===== 子层 1：自注意力 + 残差 =====
        # 做什么：x = x + Attention(Norm(x))
        # 为什么：模型学的是要对 x 做什么**改动**（增量），
        #        而不是用什么整个替换掉 x。这样更容易学。
        #        如果注意力帮不上忙，它输出接近零就行。
        x = x + self.attention(self.norm1(x), mask)

        # ===== 子层 2：前馈网络 + 残差 =====
        # 做什么：x = x + FFN(Norm(x))
        # 为什么：同样的残差模式。通过注意力交换完信息后，
        #        每个 token 再通过 FFN 独立「思考」。
        #        注意力 = 小组讨论。FFN = 自己反思。
        x = x + self.ffn(self.norm2(x))

        return x
```

## 架构图

图中 `batch_size` 是一批序列的数量，`seq_len` 是每条序列的长度。两次残差相加的张量形状相同。SwiGLU 内部只改变最后一维：`w1` 和 `w2` 都投影到 `hidden_dim`，逐元素相乘后再由 `w3` 投影回 `d_model`。

```mermaid
graph TD
    IN["输入 x<br/>(batch_size, seq_len, d_model)"] --> N1["norm1（RMSNorm）<br/>(batch_size, seq_len, d_model)"]
    N1 --> ATT["attention（多头自注意力）<br/>(batch_size, seq_len, d_model)"]
    ATT --> PLUS1(("+"))
    IN --> PLUS1
    PLUS1 --> MID["注意力残差后的 x<br/>(batch_size, seq_len, d_model)"]
    MID --> N2["norm2（RMSNorm）<br/>(batch_size, seq_len, d_model)"]
    N2 --> W1["SiLU(w1(x))<br/>(batch_size, seq_len, hidden_dim)"]
    N2 --> W2["w2(x)<br/>(batch_size, seq_len, hidden_dim)"]
    W1 --> MUL["逐元素相乘<br/>(batch_size, seq_len, hidden_dim)"]
    W2 --> MUL
    MUL --> FFN["w3<br/>(batch_size, seq_len, d_model)"]
    FFN --> PLUS2(("+"))
    MID --> PLUS2
    PLUS2 --> OUT["输出 x<br/>(batch_size, seq_len, d_model)"]

    style IN fill:#1565c0,stroke:#0d47a1,color:#ffffff
    style OUT fill:#2e7d32,stroke:#1b5e20,color:#ffffff
    style ATT fill:#ef6c00,stroke:#bf360c,color:#ffffff
    style FFN fill:#6a1b9a,stroke:#4a148c,color:#ffffff
    style PLUS1 fill:#c2185b,stroke:#880e4f,color:#ffffff
    style PLUS2 fill:#c2185b,stroke:#880e4f,color:#ffffff
```

---

**上一章：**[第 5 章：注意力](05_attention.md)
**下一章：**[第 7 章：完整的 GPT 模型](07_gpt_model.md)

---

<sub>本章译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
