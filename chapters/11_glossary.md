# 第 11 章：现代技术术语表

## 完整架构图

```mermaid
graph TD
    T["输入 Token"] --> E["Token 嵌入"]
    E --> L["x N 个 Transformer 块"]

    subgraph Block["一个 Transformer 块"]
        N1["RMSNorm"] --> A["多头注意力<br/>+ RoPE + 因果掩码"]
        A --> R1(("+"))
        N1 --> R1
        R1 --> N2["RMSNorm"]
        N2 --> F["SwiGLU FFN<br/>d_model -> 4 倍 -> d_model"]
        F --> R2(("+"))
        R1 --> R2
    end

    L --> FN["最后的 RMSNorm"]
    FN --> H["LM Head -> vocab_size"]
```

## 技术一览

| 技术 | 老做法 | 现代做法 | 好在哪 |
|---|---|---|---|
| **位置编码** | 可学习（GPT-2）或正弦 | **RoPE**（LLaMA、Mistral） | 表达相对位置，任意长度 |
| **归一化** | LayerNorm | **RMSNorm**（LLaMA） | 快约 15%，效果一样 |
| **激活函数** | ReLU 或 GELU | **SwiGLU**（PaLM、LLaMA） | 规模大时效果更好 |
| **归一化位置** | Post-Norm（子层之后） | **Pre-Norm**（GPT-3、LLaMA） | 训练稳定得多 |
| **优化器** | SGD 或 Adam | **AdamW**（解耦的权重衰减） | 泛化更好 |
| **学习率安排** | 固定或阶梯式 | **带预热的余弦** | 收敛更平滑 |
| **精度** | Float32 | **bfloat16 混合精度** | 快一倍，内存减半 |
| **梯度裁剪** | 不做或随手设 | **最大范数 1.0** | 防止梯度爆炸 |
| **权重初始化** | Xavier 均匀分布 | **Normal(0, 0.02)** | GPT 家族的标准做法 |
| **权重共享** | 嵌入和输出各一套 | **共享权重** | 参数更少，信号更多 |
| **训练目标** | 掩码语言模型（BERT） | **预测下一个 token** | 能生成文本 |

## 参数量拆解

我们这个 1.51 亿参数的模型（LLaMA 风格，带 SwiGLU）：

```
Token 嵌入：   vocab_size x d_model = 50,257 x 768 = 38,597,376

每个 Transformer 块（一共 12 个）：
  注意力 QKV：   3 x 768 x 768 = 1,769,472
  注意力输出：   768 x 768     =   589,824
  SwiGLU w1：    768 x 3072    = 2,359,296
  SwiGLU w2：    768 x 3072    = 2,359,296
  SwiGLU w3：    3072 x 768    = 2,359,296
  RMSNorm x2：   768 + 768     =     1,536
  每块合计：                   = 9,438,720

12 个块：  12 x 9,438,720     = 113,264,640

最后的 RMSNorm：               =       768
LM Head：和嵌入共享            =         0（权重共享！）

总计：38,597,376 + 113,264,640 + 768 = 151,862,784 个参数

作为对比：标准的 GPT-2（不用 SwiGLU，用 GELU 的 FFN）
大约有 1.24 亿个参数。SwiGLU 把 FFN 的 2 个权重矩阵
换成了 3 个带门控的矩阵，多出大约 2800 万个参数。
```

## 你做出了什么

跟着本书走下来，你用公开资料里最好的那些技术，搭出了一个 **LLaMA 风格的纯解码器 Transformer**：

- 一个 **BPE 分词器**（和 GPT-2/3/4 同一种算法）
- 一个带现代改进的 **Transformer**：
  - 多头注意力 + **RoPE** 位置编码（LLaMA、Mistral、Qwen）
  - **RMSNorm** 归一化（LLaMA、Mistral、Gemma）
  - **SwiGLU** 激活函数（PaLM、LLaMA、Gemini）
  - **Pre-Norm** 残差连接（GPT-3 及所有现代模型）
  - 嵌入和输出之间的**权重共享**（GPT-2/3）
  - 用于自回归训练的**因果掩码**（所有 GPT 家族模型）
- 一套**完整的训练流程**：
  - AdamW + 解耦的权重衰减
  - 带预热的余弦学习率
  - 梯度累积
  - 混合精度（bfloat16）
  - 梯度裁剪
  - 保存检查点
- 一个**推理引擎**，支持：
  - Temperature 缩放
  - Top-K 和 Top-P 采样

## 接下来可以做什么

| 实验 | 改什么 | 你会学到 |
|---|---|---|
| 更大的模型 | 增加层数、d_model | 规模怎样提升质量 |
| 更多数据 | 完整的 WikiText + BookCorpus | 数据质量的影响 |
| Flash Attention | 换成 flash_attn | 快 2 到 5 倍，上下文更长 |
| 分组查询注意力 | 减少 KV 头 | 高效推理 |
| LoRA 微调 | 加上低秩适配器 | 不用完整训练就能微调 |
| KV Cache | 缓存 key-value 对 | 生成快 100 倍 |
| 混合专家 | 把 token 分给不同的专家 | GPT-4 怎样扩大规模 |

## 各项技术出自哪个模型

| 技术 | GPT-2（2019） | GPT-3（2020） | LLaMA（2023） | LLaMA 3 / Mistral / Qwen 2.5（2024-25） | GPT-4 / Claude |
|---|---|---|---|---|---|
| 纯解码器 | 是 | 是 | 是 | 是 | 可能是 |
| 可学习位置向量 | 是 | 是 | 否 | 否 | 未知 |
| **RoPE** | 否 | 否 | 是 | 是 | 未知 |
| LayerNorm | 是 | 是 | 否 | 否 | 未知 |
| **RMSNorm** | 否 | 否 | 是 | 是 | 未知 |
| GELU | 是 | 是 | 否 | 否 | 未知 |
| **SwiGLU** | 否 | 否 | 是 | 是 | 未知 |
| Pre-Norm | 否 | 是 | 是 | 是 | 可能是 |
| 权重共享 | 是 | 可能是 | 是 | 是 | 未知 |
| AdamW | 否 | 是 | 是 | 是 | 可能是 |

> 📌 **中文版注**：这张表有两处和公开资料不太一致，供参考。一是 GPT-2 的论文提到把 LayerNorm 移到了每个子块的输入处，也就是已经用了 Pre-Norm。二是 LLaMA 1/2 和 Llama 3 的主力尺寸（8B、70B）并没有共享嵌入和输出权重，只有 Llama 3.2 的 1B、3B 等小模型用了权重共享。

> **一句话总结**：本书教的是 **LLaMA 3 / Mistral / Qwen 2.5 的架构**，也就是**有公开资料可查**的最新水平。GPT-4 和 Claude 用的技术可能相同也可能不同，我们就是不知道。但上面列出的每个模型都建立在同一个 Transformer 基础上，所以学会这套架构，你就懂了**所有**现代大模型背后的核心原理。

---

**上一章：**[第 10 章：完整脚本](10_full_script.md)
**从头再来：**[第 0 章：总览](00_overview.md)

---

<sub>本章译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
