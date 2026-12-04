# 混合专家：不用全面变大也能扩展

## 简单说

混合专家（Mixture of Experts，MoE）模型里不是一个前馈网络，而是很多个，每个 token 只被送到其中少数几个。模型的总参数比标准模型多得多，但处理任何一个 token 时只用到其中一小部分。Mixtral 8x7B、GPT-4 这类模型就是这样，用小得多的模型的计算成本，拿到大得多的模型的效果。

可以想成一家医院。标准模型只有一个医生，所有病人都找他看。MoE 模型有很多专科医生，每个病人被分诊到最对口的两三位那里。医院整体的专业能力更强，但每个病人只占用相关专科医生的时间。

## 放在哪里

MoE 替换的是每个 Transformer 块里的前馈网络。注意力不变，归一化不变，只有 FFN 从一个稠密网络，变成一组专家加一个决定用哪些专家的路由器（router）。

```
Standard transformer block:
  x → RMSNorm → Attention → +x
    → RMSNorm → FFN → +x

MoE transformer block:
  x → RMSNorm → Attention → +x
    → RMSNorm → Router → Expert 1 (used 30% of the time)
                      → Expert 2 (used 25%)
                      → Expert 3 (used 20%)
                      → ...
                      → Expert 8 (used 5%)
                                → Combine outputs → +x
```

（标准块：归一化 → 注意力 → 残差；归一化 → FFN → 残差。MoE 块：注意力部分不变；FFN 换成路由器把 token 分给专家 1 到专家 8（各自被用到的比例不同），再把输出合并，加上残差。）

每个专家都是一整个前馈网络，结构和我们标准的 SwiGLU FFN 一样，输入输出维度也一样。区别只是有 8 个，而不是 1 个。

## 为什么 MoE 行得通

稠密模型对每个 token 都动用全部参数，这很浪费。有些参数管语法，有些管事实，有些管推理；对任何一个 token 来说，真正有用的只是其中一部分，其余的只是添噪声，或者实际上闲着。

MoE 让不同的 token 走模型里不同的路径。表示动词的 token，可能用上擅长动词变位和论元结构的专家；表示名词的 token，可能用上擅长实体识别和指代消解的专家。路由器学会把每个 token 送到合适的专家那里。

因为专家有好几份，总参数量更大；但每个 token 只激活少数几个专家，所以每个 token 的计算成本差不多。模型容量变大了，计算量没变大。这就是「总参数多、激活参数少」。

> 📌 **中文版注：** 「动词专家」「名词专家」是比喻。研究者分析训练好的 MoE 模型发现，专家的分工往往和语义主题关系不大，更多是按 token 的类型、标点、甚至位置来分，没有人类想象的那么整齐。Mixtral 论文里就提到，没观察到专家按学科领域分工。

## 路由器

路由器是一个很小的线性层，输入一个 token 的隐藏状态，给每个专家打一个分，token 被送到得分最高的那几个专家。

```python
class Router(nn.Module):
    def __init__(self, d_model, num_experts, top_k=2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x):
        # x: [batch, seq, d_model]
        logits = self.gate(x)  # [batch, seq, num_experts]

        # 每个 token 选出得分前 k 的专家
        top_k_logits, top_k_indices = torch.topk(logits, self.top_k, dim=-1)
        top_k_weights = F.softmax(top_k_logits, dim=-1)

        return top_k_indices, top_k_weights
```

对每个 token，路由器选出得分最高的两个专家，并给每个被选中的专家一个权重，决定它对最终输出贡献多少。权重是对前 k 个 logits 做 softmax 得到的，所以加起来等于 1。

## 前 k 个

模型不用所有专家，每个 token 只用前两名，这是 MoE 高效的关键。8 个专家、选前 2 个，每个 token 只激活 25% 的 FFN 参数。模型的 FFN 参数是稠密模型的 8 倍，计算量却只有 2 倍。

```
Dense model FFN:    768 → 3072 → 768   (7.1M params per block)
MoE model FFN:      8 × (768 → 3072 → 768) = 56.7M params per block
Active per token:   2 × (768 → 3072 → 768) = 14.2M params used

Total FFN params:   8× larger
Active compute:     2× larger (top-2 of 8)
```

（稠密 FFN 每块 710 万参数；8 个专家每块 5670 万；每个 token 实际用到 2 个，1420 万。总参数 8 倍，计算量 2 倍。）

用 2 倍的计算换来 8 倍的容量。专家越多，这个比例越好：64 个专家、选前 2 个，就是 2 倍计算换 64 倍容量。

## 负载均衡

路由器可能学会总把 token 送给同一个专家：专家 1 收到 80% 的 token，专家 2 到 8 闲着。模型实际上退化成了一个稠密模型，外加 7 个浪费掉的专家。

防止这种情况需要负载均衡损失（load balancing loss），鼓励路由器把 token 平均分给各个专家，让每个专家在训练过程中收到的 token 数量大致相同。

```python
def load_balancing_loss(router_logits, expert_mask, num_experts):
    """
    router_logits: [batch * seq, num_experts]：路由器的原始分数
    expert_mask:   [batch * seq, num_experts]：专家被选中则为 1

    返回一个标量损失，惩罚不均匀的路由。
    每个专家收到的 token 一样多时，损失最小。
    """
    # 分到每个专家的 token 比例
    fraction_per_expert = expert_mask.float().mean(dim=0)

    # 每个专家的平均路由概率
    router_probs = F.softmax(router_logits, dim=-1)
    avg_prob_per_expert = router_probs.mean(dim=0)

    # 损失 = 专家数 × sum(比例 × 概率)
    # 比例和概率都均匀时最小
    return num_experts * (fraction_per_expert * avg_prob_per_expert).sum()
```

> 📌 **中文版注：** 原文 docstring 说「均匀时损失为 0」，不对：这个损失在完全均匀时取最小值 1（top-1 路由时），不是 0。这个写法来自 Google 2021 年的 Switch Transformer 论文。

负载均衡损失以很小的系数（通常是 0.01）加到主要的语言建模损失上，推动路由器均匀使用专家，又不至于喧宾夺主。

> 📌 **中文版注：** DeepSeek-V3 换了一种思路，叫「无辅助损失的负载均衡」：不加这个额外的损失（它会和主任务抢梯度、拉低效果），而是给每个专家的路由分数加一个偏置项，哪个专家太忙就调低它的偏置、太闲就调高，偏置只影响选谁，不参与梯度。

## 专家容量

即使有负载均衡，在某一批里有的专家还是会比别的收到更多 token。为了防止内存突然暴涨，每个专家有一个容量上限。送给某个专家的 token 超过容量，多出来的就被丢弃，直接通过残差连接原样传下去。

```
Expert capacity = (tokens_per_batch / num_experts) × capacity_factor

capacity_factor = 1.25 means each expert can handle 25% more tokens
than its fair share. Overflow tokens above this limit are dropped.
```

（专家容量 = 每批 token 数 ÷ 专家数 × 容量系数。容量系数 1.25 表示每个专家能多处理 25% 的 token，超过的被丢弃。）

容量系数通常在 1.0 到 1.5 之间。太高会浪费计算，因为专家预留了位置却收不到那么多 token；太低会增加丢 token 的概率，损害模型质量。

被丢弃的 token 也不是完全损失了。残差连接仍然把它的信息往下传，这个 token 只是跳过了这一层的 FFN，由下一层的专家继续处理。

## 完整的 MoE Transformer 块

```python
class MoETransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, num_experts=8, top_k=2):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attention = MultiHeadAttention(d_model, num_heads)
        self.norm2 = RMSNorm(d_model)

        # 用 MoE 替换单个 FFN
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([
            SwiGLU(d_model) for _ in range(num_experts)
        ])
        self.num_experts = num_experts
        self.top_k = top_k

    def forward(self, x, mask=None):
        batch, seq, d_model = x.shape

        # 注意力
        x = x + self.attention(self.norm1(x), mask)

        # MoE 前馈层
        residual = x
        x = self.norm2(x)

        # 把 token 路由给专家
        logits = self.router(x)  # [batch, seq, num_experts]
        top_k_logits, top_k_indices = torch.topk(logits, self.top_k, dim=-1)
        top_k_weights = F.softmax(top_k_logits, dim=-1)  # [batch, seq, top_k]

        # 让 token 经过被选中的专家
        output = torch.zeros_like(x)
        for expert_idx in range(self.num_experts):
            # 找出被路由到这个专家的 token
            expert_mask = (top_k_indices == expert_idx).any(dim=-1)
            if not expert_mask.any():
                continue

            # 取出这个专家要处理的 token
            tokens = x[expert_mask]  # [num_routed, d_model]

            # 送进专家
            expert_output = self.experts[expert_idx](tokens)

            # 乘上路由器给这个专家的权重
            weight_idx = (top_k_indices == expert_idx).float().argmax(dim=-1)
            weights = top_k_weights[expert_mask]
            weights = weights.gather(-1, weight_idx.unsqueeze(-1))

            # 累加加权后的输出
            output[expert_mask] += weights * expert_output

        x = residual + output
        return x
```

前向传播是在逐个专家循环。纯 Python 写这样很慢，优化过的实现会把所有专家的计算打包成一次矩阵乘法。Megablocks、DeepSpeed MoE 这类库能高效处理。

> 📌 **中文版注：** 这段代码有一处要改：`weight_idx` 是对**所有** token 算的，要先用 `expert_mask` 筛一下（写成 `weight_idx[expert_mask]`），否则形状对不上会报错。`SwiGLU(d_model)` 可以直接用，本仓库 `main.py` 里的定义是 `SwiGLU(d_model, expansion_factor=4)`。另外这段代码没有容量上限，也没有算负载均衡损失，只演示路由本身。

## 哪些模型用了 MoE

| 模型 | 总参数 | 激活参数 | 每层专家数 | Top-k |
|---|---|---|---|---|
| Mixtral 8x7B | 46.7B | 12.9B | 8 | 2 |
| Mixtral 8x22B | 141B | 39B | 8 | 2 |
| GPT-4（传闻） | 约 1.7T | 约 280B | 8 或 16 | 2 |
| Gemini 1.5（传闻） | 未知 | 未知 | 未知 | 未知 |
| Switch Transformer | 1.6T | 1.6T | 2048 | 1 |
| GLaM | 1.2T | 96B | 64 | 2 |

> 📌 **中文版注：** Switch Transformer 这一行的「激活参数 1.6T」是错的：它用 top-1 路由，每个 token 只走 2048 个专家里的 1 个，激活参数只是总量的很小一部分。补几个国产模型（来自各自技术报告）：
>
> | 模型 | 总参数 | 激活参数 | 每层专家数 | Top-k |
> |---|---|---|---|---|
> | DeepSeek-V3 | 671B | 37B | 256 个路由专家 + 1 个共享专家 | 8 |
> | Qwen3-235B-A22B | 235B | 22B | 128 | 8 |
>
> 国产 MoE 的一个重要思路来自 DeepSeek 2024 年的 DeepSeekMoE 论文：**细粒度专家**（把专家切得更小、数量更多，每个 token 选更多个）加**共享专家**（有几个专家所有 token 都会经过，负责通用知识，其余专家就能更专）。名字里的「A22B」就是激活 22B 的意思。

激活参数这一列决定推理速度。Mixtral 8x7B 存在硬盘上有 467 亿参数，但每个 token 只激活 129 亿，跑起来大约和 130 亿参数的稠密模型一样快，效果却能追上大得多的模型。

Switch Transformer 用的是 top-1 路由，每个 token 只送给一个专家。这样效率最高，但会损失质量，因为 token 享受不到多个专家的好处。大多数现代 MoE 模型选 top-2 作为最佳点。

> 📌 **中文版注：** 「top-2 是最佳点」是 2023 年 Mixtral 那一代的说法。从上表能看到，DeepSeek-V3、Qwen3 这些新一代 MoE 都改成了「专家更多更小、每次选 8 个」。

## 为什么不到处用 MoE

MoE 有缺点。模型本身更大，存储要更多内存。处理长序列时推理内存主要被 KV 缓存占用，而不是模型权重，所以这一点没看起来那么严重。但加载一个 470 亿参数的模型，还是比加载 130 亿参数的需要更多显存，哪怕两者跑得差不多快。

> 📌 **中文版注：** 这对个人用户其实是最大的门槛：DeepSeek-V3 每个 token 只激活 37B，但 671B 的权重得全部放进显存（或内存）里，本地部署满血版要好几张 80GB 的卡。大家在自己电脑上跑的「DeepSeek」，多半是用 R1 的输出蒸馏出来的 Qwen 或 LLaMA 小模型，结构是稠密的，不是 MoE。

训练更难。负载均衡损失和专家容量限制增加了复杂度；路由器可能坍缩成总用同一个专家，需要监控和干预；MoE 模型比稠密模型更容易训练不稳定。

微调 MoE 模型更麻烦。用 LoRA 时，要决定是改专家、改路由器，还是两个都改。专家和路由器之间的相互作用，目前还不像标准 Transformer 组件那样被理解透彻。

## 我们的模型要不要加 MoE

我们的模型太小了，用不上 MoE。专家的数量应该超过「有用的专门化方向」的数量；只有 4 层、1.52 亿参数，没有足够多不同的语言规律可供专家各自专精。每层一个 FFN 就够了。

> 📌 **中文版注：** 这里的数字前后矛盾：本仓库 4 层的 tiny 配置约 1700 万参数（中文版用 8000 词表约 620 万），1.52 亿是 12 层的 GPT-2 Small 规模。结论不变。

MoE 大约从 10 亿参数开始有帮助。再小的话，路由和负载均衡的开销会超过增加容量的好处。MoE 的最佳区间是 100 亿参数以上的模型，稀疏激活省下的计算量很可观。

## 需要记住的

混合专家模型把每个前馈网络换成多个专家网络，路由器把每个 token 送到得分最高的一两个专家。模型总参数更多，但每个 token 只用一小部分，从而用较小模型的计算成本拿到大模型的容量。

负载均衡保证所有专家都被用上，而不是坍缩到某一个最受宠的专家；专家容量限制防止路由不均导致内存暴涨。路由器和专家与模型其他部分一起训练。

MoE 很可能是 GPT-4 和 Gemini 背后的架构，也是在稠密训练贵到无法承受之后继续扩大模型最实用的办法。理解 MoE，就是理解最大的 AI 系统是怎么搭起来的。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
