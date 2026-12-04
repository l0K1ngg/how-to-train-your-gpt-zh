# SwiGLU：会"看情况放行"的激活函数

## 是什么

SwiGLU 是现代 Transformer 前馈网络里用的激活函数。激活函数决定有多少信息能通过一层。老式激活函数就是个简单的开关，要么开要么关。SwiGLU 聪明一些：它多了一条像闸门一样的通路，闸门自己学会什么时候放信息过去、什么时候拦住。

可以想成水龙头。ReLU 是只有全开和全关两档的水龙头，没有中间状态。SwiGLU 是能拧到任意位置的水龙头：开一点是细流，开一半是中等水量，全开就是全部放行。模型会为每个输入学会拧到合适的位置。

## 用在哪里

SwiGLU 在每个 Transformer 块里面，替代前馈网络里的老式激活函数。每次一个 token 经过前馈层，都由 SwiGLU 决定哪些信息留下、哪些扔掉。

```
Transformer 块：
  x → RMSNorm → Attention → +x
    → RMSNorm → SwiGLU FFN → +x
                   ^^^^^^
                   就是这里
```

LLaMA、PaLM、Gemini 以及 2022 年以后的大多数模型都用 SwiGLU。GPT-2 和 GPT-3 用的是 GELU，那是之前最好的选择。SwiGLU 在各种规模上都胜过 GELU。

> 📌 **中文版注**：国内的 Qwen、DeepSeek、GLM、Baichuan 等开源模型也都用 SwiGLU。"各种规模都胜过"出自 Shazeer 论文里的实验，属于经验结论，不是理论保证。

## 为什么不用 ReLU 或 GELU

ReLU 是最简单的激活函数：负数输出 0，正数原样输出。

```
ReLU(x): max(0, x)

ReLU(-3.2) = 0    （被拦住）
ReLU(0.5)  = 0.5  （放行）
ReLU(4.1)  = 4.1  （放行）
```

ReLU 的问题在于 0 处一刀切。任何负值都被彻底抹掉，信息永远没了。这叫"ReLU 死亡"问题：只收到负输入的神经元再也不会被激活，成了摆设。

GELU 把这一刀切改成了平滑过渡。负输入不再直接变 0，而是输出很小的值。

```
GELU(-3.2) ≈ -0.002  （基本拦住，但没死）
GELU(0.5)  ≈ 0.346   （部分放行）
GELU(4.1)  ≈ 4.100   （基本全放行）
```

GELU 比 ReLU 好，但它还是只有一个判断标准，所有输入一视同仁。模型没办法决定"**这个**输入应该比**那个**输入放得更多"。

SwiGLU 加了一道闸门。输入分成两条路：一条像普通激活函数那样算出值，另一条算出这些值该保留多少。两条路用的是同一个输入，但权重不同，各自学习。

```
SwiGLU(x) = (SiLU(x × W₁)) × (x × W₂)

第 1 条路（值）：  SiLU(x × W₁) → 信息本身
第 2 条路（闸门）：x × W₂       → 放多少信息过去
```

闸门可以输出任何数。闸门输出 0.1，值就只剩一成；闸门输出 5.0，值就放大五倍。模型自己学会该放大什么、压低什么。这就是 SwiGLU 在大规模模型上比 ReLU 和 GELU 都好的原因。

## 什么时候发明的

提出 SwiGLU 的论文发表于 2020 年，作者是 Noam Shazeer，他也是 Transformer 的共同发明人之一。论文比较了很多激活函数的变体，发现门控线性单元一直胜出。PaLM 在 2022 年采用了它，LLaMA 在 2023 年采用，现在它已经是标准做法。

## 一步步看它怎么算

我们跟着一个数走一遍 SwiGLU。

### 准备

```
输入 x = 1.5

权重（训练时学到的）：
W₁ = 0.8   （值那条路）
W₂ = 2.0   （闸门那条路）
```

### 第 1 条路：算值

先把输入乘以 W₁。

```
x × W₁ = 1.5 × 0.8 = 1.2
```

再过 SiLU。SiLU 也叫 Swish 函数，就是 x 乘以 x 的 sigmoid。

```
SiLU(1.2) = 1.2 × sigmoid(1.2)

sigmoid(1.2) = 1 / (1 + e^(-1.2))
             = 1 / (1 + 0.301)
             = 1 / 1.301
             = 0.769

SiLU(1.2) = 1.2 × 0.769 = 0.922
```

SiLU 得到 0.922，这是处理后的值。

### 第 2 条路：算闸门

直接把输入乘以 W₂。

```
x × W₂ = 1.5 × 2.0 = 3.0
```

闸门值是 3.0，意思是放三倍的信息过去，闸门大开。

### 两条路合起来

把值乘以闸门。

```
output = 0.922 × 3.0 = 2.766
```

如果闸门小一点，比如 0.1，输出就是 0.092；闸门是 0，输出就是 0。一切由闸门说了算。

### 负输入呢

试试输入 -2.0。

```
x = -2.0

第 1 条路（值）：
  x × W₁ = -2.0 × 0.8 = -1.6
  SiLU(-1.6) = -1.6 × sigmoid(-1.6)
  sigmoid(-1.6) = 1 / (1 + e^1.6) = 1 / 5.953 = 0.168
  SiLU(-1.6) = -1.6 × 0.168 = -0.269

第 2 条路（闸门）：
  x × W₂ = -2.0 × 2.0 = -4.0

合起来：
  output = -0.269 × (-4.0) = 1.076
```

输入是负的，输出却是正的。因为值和闸门两条路都变成了负数，负负得正。门控机制让模型在需要时可以把负信号变成正信号，多了一份灵活。换成 ReLU，这里直接输出 0，信息全丢了。

## 一个小代码例子

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    def __init__(self, d_model, expansion_factor=4):
        super().__init__()
        hidden_dim = expansion_factor * d_model
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x):
        # 第 1 条路：经过 SiLU 的值
        values = F.silu(self.w1(x))
        # 第 2 条路：控制放行多少的闸门
        gates = self.w2(x)
        # 合起来，再投影回原来的维度
        return self.w3(values * gates)

# 用随机输入测试
d_model = 4
ffn = SwiGLU(d_model)
x = torch.tensor([[1.5, -2.0, 0.3, 4.1]])

output = ffn(x)
print(f"Input:  {x}")
print(f"Output: {output}")
print(f"Shape preserved: {x.shape == output.shape}")
```

运行后你会看到类似这样的输出：

```
Input:  tensor([[ 1.5000, -2.0000,  0.3000,  4.1000]])
Output: tensor([[-1.234,  0.567, -0.891,  2.345]])
Shape preserved: True
```

> 📌 **中文版注**：权重是随机初始化的，每次运行 Output 的数字都不一样，上面只是示意。能确定的只有最后一行 `True`。

## 扩展倍数为什么重要

注意代码里的隐藏维度是输入维度的四倍，这就是扩展倍数。网络先从 d_model 扩到四倍 d_model，再缩回来。

```
768 → 3072 → 768
```

这种先扩再缩的结构，给了网络加工信息的空间。中间那层的神经元比输入输出多得多，好比先把水管加粗，让更多水流过，再收窄。多出来的宽度让模型能学更复杂的变换。

SwiGLU 用三个权重矩阵，而 ReLU 或 GELU 网络只用两个，多出来的那个给闸门用。所以同样的扩展倍数下，SwiGLU 比普通 FFN 大约多 50% 参数。对我们 GPT-2 规模的模型，这会多出大约 2800 万参数。每一个参数都在为效果出力。

> 📌 **中文版注**：为了不多出这 50% 参数，LLaMA 实际把隐藏维度取成约 8/3 × d_model（而不是 4 倍），这样三个矩阵的参数总量和普通 4 倍 FFN 持平。本教程为了简单直接用了 4 倍，详见第 6 章的中文版注。

## 要记住的

SwiGLU 是一种带闸门的激活函数。它把前馈网络拆成值和闸门两条路，闸门控制每个值能通过多少。这比对所有输入一视同仁的 ReLU 和 GELU 更灵活。

值那条路上的 SiLU 提供平滑的非线性，闸门那条路提供自适应的过滤。两者合起来，在大规模模型上胜过所有老式激活函数。

每个现代语言模型都用 SwiGLU。每次前向传播多做一次矩阵乘法，换来的是各项关键指标上实打实的提升。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
