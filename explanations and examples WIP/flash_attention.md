# Flash Attention：让注意力跑得更快

## 简单说

Flash Attention 不是一种新的注意力，而是同样的数学跑得更快。标准注意力先算出完整的 Q 乘 K 转置矩阵，再做 softmax，再乘 V，这要在 GPU 显存里读写一个巨大的中间矩阵。Flash Attention 完全不存这个矩阵：它把注意力切成小块来算，所有东西都留在 GPU 芯片上的高速内存里。结果是长序列的训练和生成快两到四倍。

2022 年以来，每一次主流大模型的训练都用了 Flash Attention。它不是可有可无的优化，而是同一块 GPU 上能训 2048 个 token 还是能训 32768 个 token 的区别。

> 📌 **中文版注：** Flash Attention 出自斯坦福的 Tri Dao 等人 2022 年的论文。之后有 2023 年的 FlashAttention-2（并行方式更好）和 2024 年专门为 H100 优化的 FlashAttention-3。

## 瓶颈在哪里

GPU 有两种内存。大的叫 HBM，也就是显存，什么都存在这里：模型权重、KV 缓存、训练数据。它很大但很慢，读一次要几百个时钟周期。小的叫 SRAM，就在 GPU 芯片上，很小（只有几 MB）但极快，读一次只要几个周期。

标准注意力的实现会把完整的注意力矩阵写进 HBM，再读回来做 softmax，再把权重写回 HBM，再读回来和 V 相乘。每一次读写都是瓶颈。

```
Standard attention memory flow:

  Q, K, V in HBM
    → Load Q, K to compute scores
    → Write scores matrix to HBM  (seq_len × seq_len)
    → Read scores from HBM for softmax
    → Write weights matrix to HBM (seq_len × seq_len)
    → Read weights and V from HBM for output computation
    → Write output to HBM

  Problem: The seq_len × seq_len matrix is huge.
  For 8192 tokens: 8192 × 8192 × 2 bytes = 134 MB just for scores.
  Every transformer layer reads and writes this.
  96 layers × 134 MB = ~13 GB of HBM traffic just for attention.
```

（标准注意力：Q、K、V 在显存里 → 读 Q、K 算分数 → 把 seq_len × seq_len 的分数矩阵写回显存 → 读出来做 softmax → 把权重矩阵写回显存 → 读权重和 V 算输出 → 把输出写回显存。8192 个 token 时，光分数矩阵就有 8192 × 8192 × 2 字节 = 134MB，96 层就是约 13GB 的显存读写。）

> 📌 **中文版注：** 134MB 还只是**一个头**的。一层有几十个头，乘上去流量更大，这也说明了为什么长序列下这个问题这么严重。

Flash Attention 从不写出完整的矩阵。它把注意力切成能整个放进 SRAM 的小块，计算都在芯片上完成，只有最终输出写回 HBM。

```
Flash Attention memory flow:

  Q, K, V in HBM
    → Load a tile of Q into SRAM
    → Load a tile of K into SRAM
    → Compute scores for this tile pair
    → Apply softmax online (incrementally)
    → Load corresponding V tile
    → Accumulate weighted values in SRAM
    → Write only the final output tile to HBM

  Result: The seq_len × seq_len matrix never exists in HBM.
  Memory traffic is proportional to seq_len, not seq_len squared.
```

（Flash Attention：把一块 Q 和一块 K 读进 SRAM → 算这一对块的分数 → 在线做 softmax → 读对应的 V 块 → 在 SRAM 里累加加权后的值 → 只把最终的输出块写回显存。完整的矩阵从没在显存里出现过。）

> 📌 **中文版注：** 「显存流量和 seq_len 成正比」不太准确。Flash Attention 论文给出的显存访问量大约是 N² × d² ÷ M（N 是序列长度，d 是每头维度，M 是 SRAM 大小），仍然和 N² 有关，只是比标准做法少了很多倍。真正变成和 N 成正比的是**额外占用的显存**：不再需要存 N × N 的矩阵。

## 两个关键想法

### 分块（tiling）

不一次处理整个 Q 和 K 矩阵，而是把它们切成小块。一块 Q 是 128 个 token × 64 维，一块 K 也是 128 × 64，这两块之间的注意力分数是 128 × 128，放得进 SRAM。一次处理一对块，把结果累加起来。

这就像一页一页地读书，而不是把所有书页摊在地板上。手里一次只能拿一页，但不需要更大的桌子也能读完整本书。

### 在线 softmax

softmax 通常要算两遍：第一遍找出最大值，保证数值稳定；第二遍算指数、再除以总和。这需要所有分数同时就位。

在线 softmax 则是每来一块分数，就增量地算一次。它维护一个「到目前为止的最大值」和「到目前为止的总和」。新来的块里出现了更大的最大值，就把之前的结果重新缩放一下。最后一块处理完，最终输出就好了，不需要第二遍。

```
Online softmax for tile i:

  m_new = max(m_old, max(scores_i))
  sum_new = sum_old × exp(m_old - m_new) + sum(exp(scores_i - m_new))
  output = (output_old × sum_old × exp(m_old - m_new)
           + V_i × sum(exp(scores_i - m_new))) / sum_new
  m_old = m_new
  sum_old = sum_new
```

最大值变大时，乘上 `exp(m_old - m_new)` 来修正旧的输出。这和一次性对所有分数做 softmax 在数学上完全等价，只是分块完成而已。

> 📌 **中文版注：** 第三行公式写错了。新块的贡献应该是「每个分数的指数」和对应的 V 做加权求和，也就是矩阵乘法 `exp(scores_i - m_new) @ V_i`，而不是 `V_i × sum(exp(...))`（先求和再乘，就把每个位置的权重抹平了）。正确写法：
>
> ```
> output = (output_old × sum_old × exp(m_old - m_new)
>          + exp(scores_i - m_new) @ V_i) / sum_new
> ```
>
> 下面的代码示例里写的是对的。

## 和因果掩码搭配时更快

带因果掩码的 Flash Attention 更快。注意力矩阵右上三角的块全是 0，根本不用算，直接跳过。长度为 N 的序列，只有大约一半的块需要计算，另一半光看掩码就知道是 0。

```
Causal attention tile pattern (N=6 tiles of 128 tokens each):

            K0  K1  K2  K3  K4  K5
         Q0 ██  ░░  ░░  ░░  ░░  ░░
         Q1 ██  ██  ░░  ░░  ░░  ░░
         Q2 ██  ██  ██  ░░  ░░  ░░
         Q3 ██  ██  ██  ██  ░░  ░░
         Q4 ██  ██  ██  ██  ██  ░░
         Q5 ██  ██  ██  ██  ██  ██

  ██ = compute this tile
  ░░ = skip (all zeros from causal mask)

  Computed tiles: 21 of 36 = 58 percent of the full matrix
```

（6 × 6 个块里，█ 是要算的，░ 是因果掩码下全为 0、可以跳过的。要算的有 21 块，占 58%。）

标准注意力还是会给右上三角写 0，Flash Attention 碰都不碰，只算左下三角。对长序列来说，这又把本来就减少了的工作量再砍掉大约一半。

## 速度差多少

在 A100 GPU 上用序列长度 2048 训练：

```
Standard attention:     85 ms per forward pass
Flash Attention V1:     24 ms per forward pass  (3.5x faster)
Flash Attention V2:     19 ms per forward pass  (4.5x faster)

Memory used for attention scores:
Standard attention:     64 MB per layer
Flash Attention:         0 MB per layer (never materialized)

Maximum sequence length on 40 GB A100:
Standard attention:     ~4096 tokens
Flash Attention:        ~16384 tokens (4× longer)
```

（标准注意力每次前向 85ms，Flash Attention V1 是 24ms，V2 是 19ms；注意力分数占用显存从每层 64MB 降到 0；40GB 的 A100 上最长序列从约 4096 提到约 16384。）

> 📌 **中文版注：** 这组数字原文没给出处，具体取决于模型大小、头数和批大小，请当成示意。论文里的实测提速是：FlashAttention-1 训练 GPT-2 端到端快约 3 倍，FlashAttention-2 的注意力计算本身比 V1 再快约 2 倍。

序列越长，速度差距越大。8192 个 token 时，Flash Attention 可以比标准注意力快 8 倍。省下来的显存，意味着同一块 GPU 上可以训练长 4 倍的序列，或者用大 4 倍的批。

## 简化版代码示意

这不是生产代码，只用来展示结构。真正的 Flash Attention 是用 CUDA C++ 写的，针对特定的 GPU 架构做了大量优化。

```python
def flash_attention_forward(Q, K, V, causal=True, block_size=128):
    """
    简化版 Flash Attention。分块计算注意力，
    避免生成完整的 N×N 注意力矩阵。
    """
    batch, heads, seq_len, head_dim = Q.shape
    scale = 1.0 / math.sqrt(head_dim)

    output = torch.zeros_like(Q)

    for i in range(0, seq_len, block_size):
        q_block = Q[:, :, i:i + block_size]
        q_max = torch.full((batch, heads, block_size, 1),
                           float('-inf'), device=Q.device)
        q_sum = torch.zeros(batch, heads, block_size, 1, device=Q.device)
        out_block = torch.zeros_like(q_block)

        j_end = (i + block_size) if causal else seq_len
        for j in range(0, j_end, block_size):
            k_block = K[:, :, j:j + block_size]
            v_block = V[:, :, j:j + block_size]

            scores = (q_block @ k_block.transpose(-2, -1)) * scale

            new_max = torch.maximum(q_max, scores.max(dim=-1, keepdim=True).values)
            correction = torch.exp(q_max - new_max)

            exp_scores = torch.exp(scores - new_max)
            new_sum = correction * q_sum + exp_scores.sum(dim=-1, keepdim=True)

            out_block = (correction * q_sum / new_sum) * out_block
            out_block = out_block + (exp_scores / new_sum) @ v_block

            q_max = new_max
            q_sum = new_sum

        output[:, :, i:i + block_size] = out_block

    return output
```

关键在于：`out_block` 在内层循环里原地累加，从来不存完整的分数矩阵。动态的最大值和总和记录着 softmax 的状态；最大值变大时，修正项会把之前的输出重新缩放。所有 K 块处理完，这一块 Q 的注意力输出就完整了。

> 📌 **中文版注：** 这段示意代码有两个坑，直接拿去和标准注意力对比结果会对不上：
> 1. **对角线上的块没加掩码。** `causal=True` 时它只是跳过了右上角的整块，但 i == j 那一块内部，前面的 token 依然能看到同一块里后面的 token。要在 `j == i` 时对 `scores` 的上三角填 `-inf`。
> 2. **序列长度不是 128 的整数倍时会报形状错误。** 最后一块不满 128 行，`q_max` 和 `q_sum` 却按 `block_size` 建的，要改成按 `q_block.shape[2]` 建。

## 这个项目里能用 Flash Attention 吗？

能。pip 包叫 `flash-attn`，装好后把注意力的前向传播换成 `flash_attn_func` 就行。但有两个前提。

第一，它只支持计算能力 8.0 及以上的 NVIDIA 显卡，也就是 A100、H100、RTX 3090、RTX 4090 这些。CPU、Apple MPS 和老显卡都不行。

第二，它要求的张量布局略有不同：输入形状要是 batch、seq_len、num_heads、head_dim，序列维在头维前面。我们的代码用的是 batch、num_heads、seq_len、head_dim，需要转置一下。

```python
# 在我们的模型里用 Flash Attention
from flash_attn import flash_attn_func

# 我们的注意力（简化）：
qkv = self.qkv_proj(x)
qkv = qkv.reshape(batch, seq, 3, num_heads, head_dim)
qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, batch, heads, seq, head_dim]
q, k, v = qkv[0], qkv[1], qkv[2]

# Flash Attention 要的是 [batch, seq, heads, head_dim]：
q = q.permute(0, 2, 1, 3)  # [batch, seq, heads, head_dim]
k = k.permute(0, 2, 1, 3)
v = v.permute(0, 2, 1, 3)

output = flash_attn_func(q, k, v, causal=True)

output = output.permute(0, 2, 1, 3)  # 换回 [batch, heads, seq, head_dim]

# 后面照常
output = output.transpose(1, 2).contiguous()
output = output.reshape(batch, seq, d_model)
output = self.out_proj(output)
```

> 📌 **中文版注：** 对大多数人来说有个更省事的办法：不装 `flash-attn`，直接用 PyTorch 2.0 起自带的 `F.scaled_dot_product_attention(q, k, v, is_causal=True)`。它接受的正好是我们代码里的 [batch, heads, seq, head_dim] 布局，不用转置；在支持的显卡上会自动选用 Flash Attention 内核，不支持时退回到其他高效实现，CPU 上也能跑。几个实用提醒：
> - `flash_attn_func` 只接受 float16 或 bfloat16 输入，float32 会直接报错。
> - `flash-attn` 要现场编译 CUDA 代码，Windows 上很难装，国内网络下载依赖也慢，能用 PyTorch 自带的就别折腾。
> - Colab 和 Kaggle 免费的 T4（计算能力 7.5）用不了 FlashAttention-2，`scaled_dot_product_attention` 会自动换成别的实现。

## 需要记住的

Flash Attention 是同样的注意力数学跑得更快。它从不把完整的 N × N 注意力矩阵写进显存，而是用芯片上的高速内存分块计算；在线 softmax 增量地算出 softmax，不需要第二遍。

序列短于 512 个 token 时差别不大；超过 2048 个 token，Flash Attention 快 3 到 8 倍。它不存注意力矩阵，所以还能省显存，同一块 GPU 上能训更长的序列或用更大的批。

2022 年以来，所有线上大模型的训练都用 Flash Attention。对认真做事的人来说，它不是可选的优化，而是必需品。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
