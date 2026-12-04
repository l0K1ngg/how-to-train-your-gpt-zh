# LoRA：低秩适配

## 简短回答

LoRA 微调模型时不改动原始权重，而是在指定的层上加几个可训练的小矩阵。最后你得到原模型加一个很小的适配器文件，通常只有几 MB。不同任务可以各训一个适配器，随时切换。一个模型，多种技能。

## 它加在哪里

LoRA 插在 Transformer 的线性层上，通常是注意力里的 query 和 value 投影，有时也包括前馈层。原始权重矩阵保持冻结，LoRA 另加两个从零开始训练的小矩阵。

```
不用 LoRA：
  output = input @ W  （W 很大，768 × 768，589,824 个参数）

用 LoRA：
  output = input @ W + input @ A @ B
                      ^^^^^^^^^^^^^^^^
                      W 冻结，A 和 B 参与训练
                      A 是 768 × 16（12,288 个参数）
                      B 是 16 × 768（12,288 个参数）
                      每层 LoRA 只多出 24,576 个参数
```

秩 r 很小，一般取 8、16 或 32，我们的例子用 16。原始权重矩阵的秩最高可以到 768，LoRA 把更新量限制成低秩。背后的假设是：微调带来的更新本来就是低秩的。把预训练模型适配到新任务，不需要满秩，一个小子空间就够了。

## 为什么管用

预训练模型的表示很丰富，权重里已经编码了语言的结构。微调不用再教一遍语言，只需要在已有理解之上教一个新行为。在丰富的表示之上教新行为，只需要很小的调整，LoRA 用紧凑的形式把这些小调整记下来。

秩 r 决定取舍。秩越高，能学的模式越复杂，但参数也越多，训练越慢。大多数指令微调任务，秩取 8 或 16 就够了。如果任务需要学新的格式或模式，秩取 32 或 64 可能更好。

## 数学

全量微调对权重矩阵 W 的更新记作 ΔW，新权重是 W + ΔW。ΔW 和 W 形状相同，768 × 768 的矩阵对应的 ΔW 有 589,824 个独立参数。

LoRA 把 ΔW 近似成两个小矩阵 A 和 B 的乘积。A 的形状是 768 × r，B 是 r × 768。A 乘 B 得到 768 × 768，但独立参数只有 2 × 768 × r 个。r 取 16 时是 24,576 个参数，压缩了 24 倍。

```
ΔW ≈ A × B

ΔW[i][j] = 对 k 从 0 到 r-1 求和：A[i][k] × B[k][j]
```

训练时 W 冻结，梯度只流过 A 和 B。A 用正态分布随机初始化，B 初始化为零，所以训练刚开始时适配器什么都不做，模型的行为和基座模型完全一样，直到 A 和 B 开始学到东西。

## alpha 参数

LoRA 有一个叫 alpha 的缩放系数。LoRA 的输出先乘以 alpha 除以秩，再加到原始输出上。

```
output = input @ W + (alpha / r) × (input @ A @ B)
```

alpha 控制适配器的影响有多大，alpha 越大，适配器对输出的影响越大。常见取值是秩的两倍，所以秩 16 时 alpha 通常取 32。

改秩的时候，alpha 和秩的比值决定了适配器的有效学习率。让 alpha 始终等于秩的两倍，比值就一直是 2，不管秩怎么变。这样调好的超参数换一个秩也能沿用。

## dropout

LoRA 适配器一般会带一个很小的 dropout，取 0.05 或 0.1，防止适配器在有限的微调数据上过拟合。基座模型的权重是冻结的，本身就起到正则化作用，适配器需要自己的一点正则化。

> 📌 **中文版注**：原文说 dropout 加在 A 的输出上。常用的 peft 库实现里，dropout 其实是加在进入 A 之前的输入上，即 `B(A(dropout(x)))`，效果差不多。

## 给哪些层加适配器

标准做法是每个注意力层的 query 和 value 投影。有些配置还会给输出投影和前馈层加适配器。加的层越多，容量越大，参数也越多。

```
最小配置（大多数任务推荐）：
  Query 投影（W_q）
  Value 投影（W_v）

标准配置（适合指令微调）：
  Query 投影（W_q）
  Value 投影（W_v）
  Key 投影（W_k）
  输出投影（W_o）

完整配置（容量最大）：
  所有线性层，包括前馈层
```

对我们这个 12 层的模型，最小配置在 1.52 亿个冻结参数之上大约多加 30 万个参数，适配器大约 2 MB。同一个模型如果全量微调，一个检查点要 600 MB。

> 📌 **中文版注**：按上面的算法，每层 q、v 两个适配器各 24,576 个参数，12 层一共是 2 × 24,576 × 12 = 589,824，约 59 万，不是 30 万。按 float32 存储约 2.4 MB，和"大约 2 MB"基本对得上。

## 合并适配器

推理时有两种选择：适配器单独放着，实时算 LoRA 的更新；或者把适配器合并进基座权重，推理更快。

```
分开放（训练和实验）：
  output = input @ W + input @ A @ B
  灵活，换适配器方便，推理稍慢。

合并（部署）：
  W_merged = W + A @ B
  output = input @ W_merged
  没有额外计算，不会变慢，但不可逆。
```

合并是单向操作，合并之后就没法把适配器从基座权重里拆出来了，但推理速度和原模型一样。大多数部署都会在上线前合并。

> 📌 **中文版注**：如果训练时用了 alpha 缩放，合并时也要带上：`W_merged = W + (alpha / r) × A @ B`。

## 一个小代码例子

```python
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, rank=16, alpha=32):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.rank = rank
        self.alpha = alpha

        self.lora_a = nn.Linear(in_features, rank, bias=False)
        self.lora_b = nn.Linear(rank, out_features, bias=False)

        nn.init.normal_(self.lora_a.weight, std=0.02)
        nn.init.zeros_(self.lora_b.weight)

        for param in self.linear.parameters():
            param.requires_grad = False

    def forward(self, x):
        base = self.linear(x)
        lora = self.lora_b(self.lora_a(x)) * (self.alpha / self.rank)
        return base + lora

# 把一个 768x768 的线性层换成 LoRA 版本
layer = LoRALinear(768, 768, rank=16)

frozen_params = sum(p.numel() for p in layer.parameters() if not p.requires_grad)
trainable_params = sum(p.numel() for p in layer.parameters() if p.requires_grad)

print(f"Frozen parameters: {frozen_params:,}")
print(f"Trainable parameters: {trainable_params:,}")
print(f"Compression ratio: {frozen_params / trainable_params:.0f}x")
```

## 要记住的

LoRA 在冻结的预训练层旁边加可训练的小矩阵，更新被限制为低秩。秩决定容量和参数量之间的取舍，alpha 控制适配器的影响大小。适配器是很小的文件，可以随意切换，合并之后推理没有额外开销。LoRA 让消费级显卡也能做微调，同时保留全量微调的大部分效果。

---

**上一篇：**[什么是微调](01_what_is_finetuning.md)
**下一篇：**[QLoRA 详解](03_qlora_explained.md)

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
