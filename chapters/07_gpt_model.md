# 第 7 章：完整的 GPT 模型

## 我们要搭什么

前 6 章做好了各个零件，现在把它们组装成一个**完整的语言模型**。它和 LLaMA 3、Mistral、Qwen 2.5 基本是同一种架构，只是缩小到能在你的 GPU 上跑。

```mermaid
graph TD
    Input["输入：Token ID<br/>[batch, seq]"] --> Emb["Token 嵌入<br/>[batch, seq, d_model]"]
    Emb --> Drop["Dropout"]
    Drop --> TB1["Transformer 块 1"]
    TB1 --> TB2["Transformer 块 2"]
    TB2 --> Dots["..."]
    Dots --> TBN["Transformer 块 N"]
    TBN --> FN["最后的 RMSNorm"]
    FN --> Head["LM Head<br/>[batch, seq, vocab_size]"]
    Head --> Loss["交叉熵损失<br/>（训练时）"]
    Head --> Sample["采样下一个 token<br/>（生成时）"]
```

## 配置：模型的「菜谱」

```python
from dataclasses import dataclass


@dataclass
class GPTConfig:
    """
    做什么：所有超参数放在一处。
    为什么：改模型大小只要改一行，不用满代码找。
    """
    # ===== 架构 =====
    vocab_size: int = 50257        # 做什么：GPT-2 词表里有 50,257 个不同的 token
    d_model: int = 768             # 做什么：每个 token 变成一个 768 维向量
                                   # 为什么：越大，意思越细腻，计算量也越大
    num_heads: int = 12            # 做什么：12 个注意力头（12 × 64 = 768）
    num_layers: int = 12           # 做什么：叠 12 个 Transformer 块
                                   # 为什么：越深推理越好，但越难训练
    max_seq_len: int = 1024        # 做什么：模型一次最多能处理多少 token

    # ===== 正则化（防止过拟合） =====
    dropout: float = 0.1           # 做什么：训练时随机关掉 10% 的神经元
    embd_dropout: float = 0.1      # 做什么：查完嵌入后马上做的 dropout

    # ===== 训练 =====
    learning_rate: float = 3e-4    # 做什么：每次更新权重的步长
    weight_decay: float = 0.1      # 做什么：惩罚过大的权重（L2 正则化）
    warmup_steps: int = 2000       # 做什么：前 2000 步逐渐提高学习率
    max_steps: int = 100000        # 做什么：总共训练多少步
    batch_size: int = 8            # 做什么：每一步在 GPU 上处理多少条序列
    grad_accum_steps: int = 4      # 做什么：累积几步的梯度（等效 batch = 8×4 = 32）
    betas: tuple = (0.9, 0.95)    # 做什么：AdamW 的动量系数
    eps: float = 1e-8              # 做什么：防止除以零的小常数

    def __post_init__(self):
        """检查配置是否自洽。"""
        assert self.d_model % self.num_heads == 0, (
            f"d_model ({self.d_model}) must be divisible by "
            f"num_heads ({self.num_heads})"
        )
```

## 完整的 GPT 模型

```python
import torch
import torch.nn as nn
import torch.nn.functional as F


class GPT(nn.Module):
    """
    做什么：一个完整的纯解码器 Transformer 语言模型。
    为什么：这一个类把我们做过的所有东西组合在一起：
           嵌入 → N 个 Transformer 块 → 输出投影。

           「纯解码器」的意思是它从左到右生成文本
           （因果的 / 自回归的），没有一个能看到整个序列的编码器。

           和下面这些模型属于同一个架构家族：
           GPT-2（12 层，768 维）、GPT-3（96 层，12288 维）、
           LLaMA 3（32 到 80 层）、Mistral（32 层）
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # ===== 1. TOKEN 嵌入 =====
        # 做什么：查找表：token ID → 稠密向量
        # 为什么：把整数（ID）转成神经网络能处理的连续向量。
        #        形状：[50257, 768]，词表里每个 token 一行
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)

        # 做什么：对嵌入做 dropout
        # 为什么：尽早做 dropout，防止模型在训练中
        #        过度依赖某些具体的嵌入值
        self.embd_dropout = nn.Dropout(config.embd_dropout)

        # ===== 2. TRANSFORMER 块 =====
        # 做什么：叠起来的 N 个一模一样的 Transformer 层
        # 为什么：nn.ModuleList 会注册每个块，PyTorch 才会追踪
        #        它们的参数用于训练。普通的 Python 列表
        #        **不会**被追踪！
        #
        #        每个块：RMSNorm → 注意力（+残差）→ RMSNorm → FFN（+残差）
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=config.d_model,
                num_heads=config.num_heads,
                dropout=config.dropout
            )
            for _ in range(config.num_layers)
        ])

        # ===== 3. 最后的归一化 =====
        # 做什么：输出头之前再做一次 RMSNorm
        # 为什么：最后一个 Transformer 块的输出是原始的（没归一化）。
        #        在投影到词表之前先归一化，
        #        LM head 拿到的输入就干净、尺度合适。
        self.final_norm = RMSNorm(config.d_model)

        # ===== 4. LM HEAD（输出投影） =====
        # 做什么：线性投影：d_model → vocab_size
        # 为什么：把每个 token 768 维的「理解」
        #        变成一个 50257 维的分数向量，
        #        每个可能的下一个 token 一个分数。
        #
        #        logits[b, t, v] = 「第 b 个 batch 里，位置 t 后面
        #                          下一个词是 token v 的分数」
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # ===== 5. 权重共享 =====
        # 做什么：嵌入层和 LM head 共用一个权重矩阵
        # 为什么：嵌入把 token 映射成向量，LM head 把向量
        #        映射回 token。这两个是**互逆**的操作！
        #
        #        共享权重有三个好处：
        #        1. 省参数：省下 50257×768 = 3860 万个参数
        #           （占 GPT-2 small 总参数的 30%！）
        #        2. 正则化更好：共享的矩阵从两个方向都能收到
        #           梯度信号，token 表示的质量更高
        #        3. 理论上优雅：输入 token 和输出 token
        #           处在同一个语义空间里
        #
        #        怎么实现：让 self.lm_head.weight 和
        #        self.token_embedding.weight 指向**同一个**张量，
        #        PyTorch 就会让两者共用同一块内存。
        self.token_embedding.weight = self.lm_head.weight

        # ===== 6. 权重初始化 =====
        # 做什么：所有权重按 Normal(0, 0.02) 初始化
        # 为什么：从正确的分布开始非常关键。
        #        太小 → 梯度消失，模型永远学不会。
        #        太大 → 激活值饱和，梯度爆炸。
        #        标准差 0.02 让数值大多落在 [-0.04, 0.04]，
        #        这对 Transformer 来说刚刚好。
        self.apply(self._init_weights)
        print(f"GPT initialized with {self.get_num_params():,} parameters")

    def _init_weights(self, module: nn.Module):
        """按 GPT-2 的方案初始化权重。"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self) -> int:
        """统计可训练参数的总数（权重 + 偏置）。"""
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor = None
    ) -> tuple:
        """
        做什么：让一批 token 序列走一遍 GPT 模型。

        参数：
            input_ids：[batch_size, seq_len]，每条序列的 token ID
            targets：  [batch_size, seq_len]，同样的 token，用来算损失
                       （模型用 input_ids[t] 预测 input_ids[t+1]）

        返回：
            logits：[batch, seq_len, vocab_size]，原始的预测分数
            loss：  标量，交叉熵（没传 targets 时为 None）

        数据集已经给好了错开一位的 targets，所以这里
        直接在所有位置上算损失（不用手动切片）。
        """
        batch_size, seq_len = input_ids.shape

        # ===== 1. 嵌入 TOKEN =====
        # 输入：[batch, seq] token ID
        # 输出：[batch, seq, d_model] 连续向量
        x = self.token_embedding(input_ids)
        x = self.embd_dropout(x)

        # ===== 2. 生成因果掩码 =====
        # 做什么：下三角掩码：token i 只能看 token 0..i
        # 为什么：没有它，模型预测下一个词时
        #        会偷看后面的 token 来「作弊」。
        mask = create_causal_mask(seq_len, input_ids.device)

        # ===== 3. TRANSFORMER 层 =====
        # 做什么：依次经过全部 N 个 Transformer 块
        # 为什么：每一层都在细化表示。靠前的层抓语法，
        #        靠后的层抓语义。
        for layer in self.layers:
            x = layer(x, mask)

        # ===== 4. 最后的归一化 =====
        x = self.final_norm(x)

        # ===== 5. 投影到词表 =====
        # 做什么：把 d_model 维的「理解」转成 vocab_size 维的分数
        # 为什么：每个位置都给每个可能的下一个 token 打一个分。
        #
        # 例子：logits[0, 3, 2603] = 9.2 的意思是：
        #   「第 0 个 batch、位置 3，token 2603（'mat'）的分数是 9.2」
        #   分数越高 = 模型越觉得是这个 token。
        logits = self.lm_head(x)  # [batch, seq_len, vocab_size]

        # ===== 6. 计算损失（只在训练时） =====
        loss = None
        if targets is not None:
            # 做什么：把 logits 和 targets 展平，再算交叉熵。
            # 为什么：数据集已经给好了错开一位的 targets，
            #        所以直接在所有位置上算损失。
            logits_flat = logits.contiguous().view(
                -1, self.config.vocab_size
            )
            targets_flat = targets.contiguous().view(-1)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss
```

## nn.Parameter、register_buffer 和普通属性有什么区别

这是个常见的困惑点，一张表说清楚：

| 类型 | 怎么创建 | 优化器会更新吗？ | 会存进 state_dict 吗？ | 会跟着 .to(device) 移动吗？ |
|---|---|---|---|---|
| `nn.Parameter` | `nn.Parameter(tensor)` | 会 | 会 | 会 |
| `register_buffer` | `self.register_buffer("name", t)` | 不会 | 会 | 会 |
| 普通属性 | `self.x = tensor` | 不会 | 不会 | 不会 |

我们的模型里：
- **nn.Parameter**：所有权重（nn.Linear、nn.Embedding 会自动创建）
- **register_buffer**：RoPE 的 cos/sin 缓存（不用学习，但要能挪到 GPU 上）
- **普通属性**：config 对象（不是张量，不用上 GPU）

## logits 实际长什么样

```python
# 前向计算之后，logits 的形状是 [batch=1, seq=6, vocab=50257]：
logits[0, 5, :]  # 位置 5 的预测（预测第 6 个 token）
# = 一个有 50257 个数的数组，比如：
# [0.1, -0.3, 0.7, ..., 9.2, ..., -2.1]
#  ^^^^  ^^^^  ^^^^       ^^^^       ^^^^
#  "the" "a"   "an"       "mat"      "xyzzy"

# softmax 之后：加起来等于 1.0 的概率
probs = softmax(logits[0, 5, :])
# [0.0001, 0.0001, 0.0003, ..., 0.45, ..., 0.0000]
#                              ^^^^
#                          "mat" 的概率是 45%

# 模型在位置 5 的前 5 个预测：
top5_indices = torch.topk(logits[0, 5, :], 5).indices
# → [2603, 4521, 1234, 8901, 345]  (token ID)
# → ["mat", "rug", "floor", "table", "chair"]
```

---

**上一章：**[第 6 章：Transformer 块](06_transformer_block.md)
**下一章：**[第 8 章：训练流程](08_training.md)

---

<sub>本章译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
