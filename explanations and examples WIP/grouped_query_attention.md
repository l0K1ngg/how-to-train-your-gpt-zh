# 分组查询注意力与多查询注意力

## 简单说

标准的多头注意力（MHA）给每个注意力头都配一套自己的查询（Query）、键（Key）和值（Value）。分组查询注意力（Grouped Query Attention，GQA）让一组查询头共用一套键和值，一对 K、V 服务好几个 Q。这能在推理时大幅缩小 KV 缓存，模型质量几乎不掉。多查询注意力（Multi-Query Attention，MQA）走到了极端：所有查询头共用唯一一套 K 和 V。

## 用在哪里

推理时模型每生成一个新 token，都要把这个 token 的键和值向量存进 KV 缓存。用标准多头注意力，缓存里每层、每个 token、每个头都要存一个 K 和一个 V。

```
Standard MHA (12 heads):
  Each new token adds: 12 K vectors + 12 V vectors
  Cache size for 1000 tokens: 24 × 1000 × head_dim floats

GQA (12 Q heads, 4 KV heads):
  Each new token adds: 4 K vectors + 4 V vectors
  Cache size for 1000 tokens: 8 × 1000 × head_dim floats
  Memory savings: 3× smaller cache

MQA (12 Q heads, 1 KV head):
  Each new token adds: 1 K vector + 1 V vector
  Cache size for 1000 tokens: 2 × 1000 × head_dim floats
  Memory savings: 12× smaller cache
```

（12 个头的标准 MHA：每个新 token 要存 12 个 K、12 个 V。GQA 用 12 个查询头、4 个 KV 头：每个 token 存 4 个 K、4 个 V，缓存缩小 3 倍。MQA 只有 1 个 KV 头：缓存缩小 12 倍。）

省下来的内存是实打实的。一个 700 亿参数的模型生成 4096 个 token，KV 缓存能有好几个 GB。砍掉 4 倍或 8 倍，就是显存装得下和直接爆显存的区别。

> 📌 **中文版注：** KV 缓存本身是什么、为什么要存，见 [KV 缓存专题](kv_cache.md)。

## 为什么行得通

真的需要十二套独立的键和值吗？标准 MHA 里每个头都有自己看输入的角度。查询头需要这种多样性，因为不同的查询在找不同的规律：语法头找主谓一致，语义头找意思上的关系，位置头找词序。

但键和值不需要那么多样。它们代表的是每个 token 能提供什么。不管哪个查询头来看，一个 token 能提供的基本信息是一样的：动词 *sat*（坐）不管被语法头还是语义头查询，提供的语义内容都相同。所以让各个头共用键和值，丢失的信息很少。

GQA 取了个折中：少数几个 KV 头提供的多样性，已经够查询头找到它们要的东西。最合适的比例大约是每个 KV 头配 4 到 8 个查询头，再多质量就会明显下降。

> 📌 **中文版注：** 上面「语法头、语义头、位置头」是帮助理解的比喻。实际训练出来的头分工没有这么清楚，也不是人指定的。

## 和标准 MHA 相比，代码改了什么

改动很小。标准 MHA 把输入投影到 3 × d_model，分给 Q、K、V；GQA 的 Q 还是投影到 d_model，K 和 V 各自只投影到 kv_heads × head_dim。

```python
# 标准多头注意力
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        # 投影到：Q（d_model）+ K（d_model）+ V（d_model）
        # 每个头都有自己的 Q、K、V

# 分组查询注意力
class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, num_heads, num_kv_heads):
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads

        # Q 投影：完整大小（每个头一份）
        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)

        # K 和 V 投影：更小（每个 KV 头一份）
        kv_dim = num_kv_heads * self.head_dim
        self.k_proj = nn.Linear(d_model, kv_dim, bias=False)
        self.v_proj = nn.Linear(d_model, kv_dim, bias=False)

        self.out_proj = nn.Linear(d_model, d_model, bias=False)
```

关键区别：`k_proj` 和 `v_proj` 投影到 `num_kv_heads × head_dim`，而不是 `num_heads × head_dim`。KV 投影更少，内存更省，推理更快。

### 前向传播

前向传播要多一步：把 KV 头复制几份，凑够和查询头一样的数量。

```python
def forward(self, x, mask=None):
    batch, seq, d_model = x.shape

    # Q 完整投影，K 和 V 用更少的头
    q = self.q_proj(x)
    q = q.reshape(batch, seq, self.num_heads, self.head_dim)
    q = q.permute(0, 2, 1, 3)

    k = self.k_proj(x)
    k = k.reshape(batch, seq, self.num_kv_heads, self.head_dim)
    k = k.permute(0, 2, 1, 3)

    v = self.v_proj(x)
    v = v.reshape(batch, seq, self.num_kv_heads, self.head_dim)
    v = v.permute(0, 2, 1, 3)

    # 复制 KV 头，凑够查询头的数量
    # 例：12 个 Q 头、4 个 KV 头 → 每个 KV 头复制 3 份
    repeat_factor = self.num_heads // self.num_kv_heads
    k = k.repeat_interleave(repeat_factor, dim=1)
    v = v.repeat_interleave(repeat_factor, dim=1)

    # 从这里开始就是标准注意力
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float('-inf'))
    weights = F.softmax(scores, dim=-1)
    output = weights @ v

    output = output.transpose(1, 2).contiguous()
    output = output.reshape(batch, seq, d_model)
    return self.out_proj(output)
```

唯一新增的操作是 `repeat_interleave`：把 4 个 KV 头各复制 3 份，得到 12 个，12 个查询头就可以对着这些复制出来的 KV 头做注意力了。

推理时，KV 缓存每层只存 `num_kv_heads` 份键和值，复制是临时做的。计算和标准注意力一样，变的只是占用的内存。

## 多查询注意力：极端情况

MQA 就是把 `num_kv_heads` 设成 1 的 GQA：所有查询头共用一个键和一个值，复制倍数等于 `num_heads`。

```python
# MQA：num_kv_heads = 1
# k_proj 只投影到 1 × head_dim 维
# v_proj 只投影到 1 × head_dim 维
# repeat_interleave(num_heads) 复制到和查询头一样多
```

MQA 是 Google 在 2019 年为翻译模型提出的。它最省内存，但质量掉得比 GQA 多。PaLM 和 Gemini 成功用上了 MQA，因为它们的模型够大，共享带来的质量损失被规模带来的提升抵消了。

> 📌 **中文版注：** MQA 出自 Noam Shazeer 2019 年的论文《Fast Transformer Decoding: One Write-Head is All You Need》；GQA 则是 Google 的 Ainslie 等人 2023 年提出的，论文里还给了一个办法：把已经训好的 MHA 模型的 KV 头分组取平均，再少量继续训练，就能转成 GQA。

## 哪些模型用了哪种

| 模型 | 结构 | Q 头 | KV 头 | 比例 |
|---|---|---|---|---|
| GPT-2 | MHA | 12 | 12 | 1:1 |
| GPT-3 | MHA | 96 | 96 | 1:1 |
| LLaMA 1 | MHA | 不定 | 不定 | 1:1 |
| LLaMA 2 7B/13B | MHA | 32 | 32 | 1:1 |
| LLaMA 2 70B | GQA | 64 | 8 | 8:1 |
| LLaMA 3 8B | GQA | 32 | 8 | 4:1 |
| LLaMA 3 70B | GQA | 64 | 8 | 8:1 |
| Mistral 7B | GQA | 32 | 8 | 4:1 |
| Gemma 7B | MHA | 16 | 16 | 1:1 |
| PaLM | MQA | 不定 | 1 | 不定 |
| Gemini | MQA | 不定 | 1 | 不定 |

> 📌 **中文版注：** 补几个国产模型（数据来自各自 config.json）：
>
> | 模型 | 结构 | Q 头 | KV 头 | 比例 |
> |---|---|---|---|---|
> | Qwen2.5-0.5B | GQA | 14 | 2 | 7:1 |
> | Qwen2.5-7B | GQA | 28 | 4 | 7:1 |
> | Qwen2.5-72B | GQA | 64 | 8 | 8:1 |
> | DeepSeek-V2 / V3 | MLA | 128 | 不适用 | 不适用 |
>
> DeepSeek 走了另一条路，叫多头潜在注意力（Multi-head Latent Attention，MLA）：不减少头数，而是把 K 和 V 先压缩成一个低维的「潜在向量」存进缓存，用的时候再还原。DeepSeek-V2 论文报告，相比它自己的 67B 稠密模型，KV 缓存减少了 93.3%。

趋势很清楚：小模型保留 MHA，因为 KV 缓存本来就不大；大模型换成 GQA，因为规模大了省内存很重要；少数超大模型干脆用 MQA，省到极致。

## 自己的模型什么时候该用 GQA

模型小于大约 130 亿参数，用 MHA 就行。KV 缓存不大，GQA 省下的内存不值得多出来的工程复杂度。

模型在 130 亿到 700 亿参数之间，GQA 是最佳选择。用 4:1 或 8:1 的比例，内存省得多，质量损失几乎测不出来。

模型超过 700 亿参数，又要同时服务很多用户，可以考虑 MQA。极致的内存节省能让一块 GPU 服务更多用户。质量损失能感觉到，但经济账往往更划算。

> 📌 **中文版注：** 「130 亿以下用 MHA 就行」已经过时了。上面的表里就能看到，LLaMA 3 8B、Mistral 7B、Qwen2.5 从 0.5B 起全系列都用了 GQA。原因是现在的上下文窗口动辄 32K、128K，小模型的 KV 缓存也会变得很大，而且部署时要同时服务很多请求。对本仓库这种几百万参数、序列长度 128 的教学模型来说，确实用不着。

## 完整的 GQA 代码示例

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class GroupedQueryAttention(nn.Module):
    def __init__(self, d_model, num_heads, num_kv_heads, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0

        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.repeat = num_heads // num_kv_heads

        self.q_proj = nn.Linear(d_model, num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, num_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, mask=None):
        batch, seq, _ = x.shape

        q = self.q_proj(x)
        q = q.reshape(batch, seq, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        k = self.k_proj(x)
        k = k.reshape(batch, seq, self.num_kv_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.repeat_interleave(self.repeat, dim=1)

        v = self.v_proj(x)
        v = v.reshape(batch, seq, self.num_kv_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.repeat_interleave(self.repeat, dim=1)

        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        weights = F.softmax(scores, dim=-1)
        output = weights @ v

        output = output.transpose(1, 2).contiguous()
        output = output.reshape(batch, seq, self.num_heads * self.head_dim)
        return self.out_proj(output)


# 内存对比
d_model = 4096
num_heads = 32
num_kv_heads = 8
seq_len = 2048
head_dim = d_model // num_heads

mha_kv_size = 2 * num_heads * seq_len * head_dim          # K + V
gqa_kv_size = 2 * num_kv_heads * seq_len * head_dim        # K + V

print(f"MHA KV cache per layer: {mha_kv_size * 2 / 1e6:.1f} MB (bfloat16)")
print(f"GQA KV cache per layer: {gqa_kv_size * 2 / 1e6:.1f} MB (bfloat16)")
print(f"Memory savings: {mha_kv_size / gqa_kv_size:.1f}x")

# 80 层的情况：
print(f"\nFor an 80 layer model:")
print(f"MHA total KV cache: {mha_kv_size * 80 * 2 / 1e9:.2f} GB")
print(f"GQA total KV cache: {gqa_kv_size * 80 * 2 / 1e9:.2f} GB")
```

> 📌 **中文版注：** 这段跑出来是每层 MHA 33.6MB、GQA 8.4MB，80 层合计 2.68GB 对 0.67GB。注意这只是**一条** 2048 token 的序列；同时服务 32 个用户，就要再乘 32，MHA 要 86GB，这才是大家拼命压缩 KV 缓存的原因。另外 `dropout` 参数在这段代码里没用上，可以忽略。

## 需要记住的

分组查询注意力让一组查询头共用键和值的头，推理时 KV 缓存缩小的倍数就是查询头和 KV 头的比例，标准是 4:1 或 8:1。质量损失很小，规模大了省下的内存非常可观。

多查询注意力是极端情况，所有查询头只用一个 KV 头，内存最省，但质量损失明显。PaLM 和 Gemini 这类足够大、能弥补损失的模型在用。

代码和标准注意力的差别很小：Q、K、V 分开投影，输出维度不同，再加一个 repeat_interleave 操作，其余注意力计算完全一样。

130 亿参数以下用标准 MHA，更大的模型换成 GQA。省下的内存，决定了一个模型是能正常服务用户，还是生成几百个 token 就爆显存。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
