# 第 5 章：注意力，最关键的那一味

> *注意力不只是 Transformer 的一部分。注意力**就是** Transformer。*

## 给 5 岁小孩的比方

你走进一个人挤人的派对，想搞清楚大家在干什么。你不会对**每个人都一样用心**地听，而是**更留意**：

- 正在跟你说话的人（相关度高）
- 嗓门特别大的人（重要性高）
- 正在聊你最喜欢的话题的那群人（和你的兴趣最匹配）

**注意力，就是模型看着所有的词，然后判断：「此时此刻，我该多在意这个词？」**

```mermaid
graph TD
    subgraph "正在读：'The cat chased the mouse because it was hungry'"
        Q["Query：'it' 指的是谁？"]
        Q -->|"🔥 高注意力 (0.72)"| C["cat"]
        Q -->|"🤔 中等注意力 (0.21)"| M["mouse"]
        Q -->|"🥶 低注意力 (0.04)"| T["the"]
        Q -->|"🥶 低注意力 (0.03)"| C2["chased"]
    end
    style Q fill:#f9a825,stroke:#f57f17,color:#000000
    style C fill:#2e7d32,stroke:#1b5e20,color:#ffffff
    style M fill:#e65100,stroke:#bf360c,color:#ffffff
```

> 📌 **中文版注**：例句意思是「猫在追老鼠，因为它饿了」。这里的「它」指猫。中文例子也一样，比如「小明没赶上车，因为他起晚了」，模型要弄清「他」是谁。

---

## 第 1 部分：自注意力，核心思路

### 它要解决什么问题

看这句话：**"The cat sat on the mat because it was warm."**（猫坐在垫子上，因为它很暖和。）

「**it**」指的是什么？猫？垫子？人一眼就知道「it」= 垫子（垫子是暖的；而猫本来就是恒温动物）。可电脑怎么想明白这一点？

**有注意力之前（RNN、LSTM）**：词是从左到右一个一个处理的。等模型读到「it」时，「mat」已经是很久以前的事了，它的信息早就淡了。

**有了注意力**：模型能同时回头看前面**所有**的词，然后判断：「mat」和「it」最匹配，因为「warm」通常和表面、物体联系在一起。

### 自注意力算的是什么

对序列里的每个词，自注意力都会给它算出一个**新的表示**，这个表示是**序列里所有词的加权混合**：

```
New("it") = 0.72 × cat + 0.21 × mouse + 0.04 × the + 0.03 × chased
```

这些权重（0.72、0.21、0.04、0.03）就是**注意力分数**，告诉我们每个词有多重要。

---

## 第 2 部分：数学，从词到注意力分数

### 一步步的算例

用**真实（简化过的）数字**走一遍注意力。为了清楚，我们用一个 `d_model=4`、`num_heads=2` 的迷你模型。

**输入**：句子 `"I love dogs"`（我爱狗）分词并嵌入之后：
```
Token 0 ("I"):    [0.5,  0.2, -0.3,  0.8]
Token 1 ("love"): [0.1, -0.5,  0.7, -0.2]
Token 2 ("dogs"): [0.9,  0.3, -0.1, -0.5]
```

### 第 1 步：从输入算出 Q、K、V

每个 token 的嵌入分别乘上三个权重矩阵，得到 Query、Key、Value 向量：

```
Q = x × W_q    (Query：「我在找什么？」)
K = x × W_k    (Key：  「我能提供什么？」)
V = x × W_v    (Value：「我实际的内容 / 信息」)
```

这三个权重矩阵 `W_q, W_k, W_v` 是**在训练中学出来的**。一开始是随机的，慢慢学会把 token 投影到有用的 Q/K/V 空间里。

在我们的迷你例子里，假设投影之后（`head_dim=2`）是：

```
Token    │ Query (Q)    │ Key (K)      │ Value (V)
─────────┼──────────────┼──────────────┼──────────────
 0:"I"   │ [ 0.8,  0.1] │ [ 0.6, -0.3] │ [ 0.4,  0.9]
 1:"love"│ [-0.2,  0.7] │ [ 0.1,  0.5] │ [-0.3,  0.2]
 2:"dogs"│ [ 0.5, -0.4] │ [-0.4,  0.8] │ [ 0.7, -0.1]
```

### 第 2 步：算注意力分数

token `i`（作为 query）和 token `j`（作为 key）之间的注意力分数就是**点积**：

```
score(i→j) = Q_i · K_j
```

它衡量 token `i` 的 query 和 token `j` 的 key 有多匹配。点积越大，相关度越高。

**算一下 token 2（"dogs"）看所有 token 的分数：**

```
score("dogs"→"I")    = Q₂ · K₀ = [0.5, -0.4] · [ 0.6, -0.3] = 0.30 + 0.12 = 0.42
score("dogs"→"love") = Q₂ · K₁ = [0.5, -0.4] · [ 0.1,  0.5] = 0.05 - 0.20 = -0.15
score("dogs"→"dogs") = Q₂ · K₂ = [0.5, -0.4] · [-0.4,  0.8] = -0.20 - 0.32 = -0.52
```

### 第 3 步：缩放分数

除以 `sqrt(head_dim)` = `sqrt(2)` ≈ 1.414：

```
为什么？如果 d_k 很大，点积会变成很大的数。
数一大，softmax 就会变得非常「尖」（一个值接近 1.0，
其余接近 0.0）→ 梯度消失 → 模型学不动了。

缩放之后，不管 d_k 多大，方差都保持在 1.0。
```

```
缩放后的分数：[0.42/1.414, -0.15/1.414, -0.52/1.414] = [0.297, -0.106, -0.368]
```

### 第 4 步：加上因果掩码（只在训练时）

训练时，位置 `i` 的 token 看不到位置 `> i` 的 token。也就是说：

```
token 0（"I"）：   只能看位置 0
token 1（"love"）：只能看位置 0、1
token 2（"dogs"）：能看位置 0、1、2
```

未来的位置被设成 `-infinity`（这样 softmax 之后它们就变成 0）。

### 第 5 步：Softmax → 注意力权重

把分数转成加起来等于 1 的概率：

```
softmax([0.297, -0.106, -0.368]) = [0.53, 0.35, 0.12]
```

**怎么理解**：处理「dogs」时，模型把：
- 53% 的注意力给了「I」
- 35% 的注意力给了「love」
- 12% 的注意力给了「dogs」（自己）

### 第 6 步：对 Value 加权求和

把每个 token 的 value 向量乘上它的注意力权重，再加起来：

```
New("dogs") = 0.53 × V("I") + 0.35 × V("love") + 0.12 × V("dogs")

            = 0.53 × [ 0.4,  0.9] + 0.35 × [-0.3,  0.2] + 0.12 × [ 0.7, -0.1]
            = [0.212, 0.477]      + [-0.105, 0.070]      + [0.084, -0.012]
            = [0.191, 0.535]
```

**这个新向量 [0.191, 0.535] 就是「dogs」的「带上下文的」表示**：它现在按相关度融合了「I」和「love」的信息。

### 完整的注意力矩阵

我们这个 3 个 token 的序列，完整的注意力权重矩阵是：

```
         │ "I"    "love"  "dogs"  ← (key：「我能提供什么」)
─────────┼──────────────────────
"I"      │ 1.00   0.00    0.00    ← "I" 只能看自己（因果）
"love"   │ 0.45   0.55    0.00    ← "love" 能看 "I" 和自己
"dogs"   │ 0.53   0.35    0.12    ← "dogs" 三个都能看
    ↑
(query：「我在找什么」)
```

这就是**因果注意力模式**：一个下三角矩阵，每一行加起来等于 1.0。每个 token 都由自己和它前面的所有 token 来构建表示。

---

## 第 3 部分：多头注意力，为什么要好几个头？

### 只有一个头的局限

只有一个注意力头时，模型要把**所有**关系平均进一个表示里。可语言里同时存在很多种关系：

```
"The teacher gave the student a book because she was proud of him."
（老师给了学生一本书，因为她为他感到骄傲。）

问：「she」是谁？  → teacher（性别一致）
问：「him」是谁？  → student（性别一致）
问：谁给了谁什么？ → teacher → student → book（句法角色）
```

一个头得把这三个答案压进同一个向量里：又乱、又丢信息、又容易混淆。

### 多头：分而治之

所以我们把注意力**并行跑好几遍**，每一遍有自己的 `W_q, W_k, W_v`：

```
头 1 学：主语和动词的关系 → "teacher" ↔ "gave"
头 2 学：代词指代        → "she" ↔ "teacher"
头 3 学：宾语关系        → "student" ↔ "book"
头 4 学：形容词和名词    → "proud" ↔ "teacher"
...
头 12：位置规律、标点等等
```

每个头的维度是 `d_model / num_heads`。GPT-2 small 是 `768 / 12 = 64`，每个头 64 维。

```mermaid
graph TD
    subgraph "同一个输入：'The teacher gave the student a book'"
        X["嵌入：[768 维向量]"]
    end

    subgraph "12 个并行的注意力头"
        X --> H1["头 1（64 维）<br/>学：主谓关系"]
        X --> H2["头 2（64 维）<br/>学：代词指代"]
        X --> H3["头 3（64 维）<br/>学：宾语关系"]
        X --> H4["..."]
        X --> H12["头 12（64 维）<br/>学：位置 / 局部"]
    end

    H1 --> C["拼接<br/>12 × 64 = 768"]
    H2 --> C
    H3 --> C
    H4 --> C
    H12 --> C

    C --> O["输出投影<br/>把各个头混合起来"]
    O --> OUT["最终：[768 维]"]
```

### 这些头实际学到了什么（来自研究）

分析训练好的 GPT-2 模型，会发现不同的头各有专长：

- **前几层（1-3）**：局部语法，比如相邻的词、标点、基本语法
- **中间层（4-8）**：语义关系，比如主谓、宾语关系、追踪实体
- **后几层（9-12）**：高层规律，比如话题连贯、否定的作用范围、指代消解

有些头会变得非常专门：
- 「重复 token 头」：复制前面出现过的 token（对重复很有用）
- 「抑制头」：主动压低对某些 token 的注意力
- 「位置头」：纯按距离来关注（往前数第 N 个词）

---

## 第 4 部分：缩放因子，一个关键细节

### 为什么是 `1/sqrt(d_k)`？

注意力的公式是：

```
Attention(Q, K, V) = softmax(QK^T / √d_k) × V
```

为什么要除以 `√d_k`？把数学走一遍：

**不缩放：**`QK^T` 的每个元素是两个长度为 `d_k` 的向量的点积。如果 Q 和 K 的每个元素均值为 0、方差为 1，那么：

```
Var(点积) = d_k
```

所以 `d_k = 64` 时，点积的方差是 64，标准差是 8。也就是说，常见的点积大约在 -24 到 +24 之间。

**问题**：数这么大时，`softmax` 会变得极其尖锐：一个值趋近 1.0，其他全都趋近 0.0。softmax 的梯度几乎处处为零，模型就学不动了。

**缩放之后**：除以 `√64 = 8`，方差变成 1.0，点积大约在 -3 到 +3 之间。softmax 输出的分布平滑得多，梯度也能正常流动。

```
不缩放：softmax([24, 8, -16]) = [0.99999988, 0.00000011, 0.00000000]  ← 没法用！
缩放后：softmax([3, 1, -2])   = [0.88, 0.12, 0.01]                    ← 能用！
```

---

## 第 5 部分：因果掩码，不许偷看未来

### 问题

训练时，我们给模型看：`"The cat sat on the mat"`

模型在位置 3（`"on"`）的任务是预测 `"the"`。可如果位置 3 能注意到位置 5（`"mat"`），模型就能**作弊**：还没预测就先看到了答案！

### 解决办法：下三角掩码

```
         │ pos0  pos1  pos2  pos3  pos4
─────────┼─────────────────────────────
pos0     │  ✓     ✗     ✗     ✗     ✗    "The" 只能看自己
pos1     │  ✓     ✓     ✗     ✗     ✗    "cat" 能看 "The" 和自己
pos2     │  ✓     ✓     ✓     ✗     ✗    "sat" 能看前三个
pos3     │  ✓     ✓     ✓     ✓     ✗    "on"  能看前四个
pos4     │  ✓     ✓     ✓     ✓     ✓    "the" 五个都能看
```

实现方法：把上三角设成 `-infinity` → softmax 之后，这些位置就变成 0.0。

```python
# 掩码之前：
attn_scores = [[0.3,  0.5,  0.2, -0.1, -0.4],  # 第 0 行
               [0.1,  0.4, -0.3,  0.6, -0.2],  # 第 1 行
               ...]

# 加上掩码（上三角 = -inf）：
attn_scores = [[0.3, -inf, -inf, -inf, -inf],  # 第 0 行：只能看位置 0
               [0.1,  0.4, -inf, -inf, -inf],  # 第 1 行：能看 0、1
               [0.5, -0.2,  0.3, -inf, -inf],  # 第 2 行：能看 0、1、2
               ...]

# softmax 之后：
attn_weights = [[1.0,  0.0,  0.0,  0.0,  0.0],  # 第 0 行：权重全在自己身上
                [0.43, 0.57, 0.0,  0.0,  0.0],  # 第 1 行：分给 0 和 1
                [0.42, 0.21, 0.37, 0.0,  0.0],  # 第 2 行：加权混合
                ...]
```

### 推理的时候

生成文本时，因果掩码是**自然成立的**：我们一次只生成一个 token，未来的 token 根本还不存在。当前 token 只能注意到之前已经生成的 token。

---

## 第 6 部分：计算复杂度，O(n²) 的难题

### 为什么长上下文很难

注意力要算 `Q @ K^T`，得到一个 `[seq_len × seq_len]` 的矩阵：

| 序列长度 | 注意力矩阵大小 | 内存（float32） |
|---|---|---|
| 1,024（GPT-2） | 1,024 × 1,024 | 4 MB |
| 2,048（GPT-3） | 2,048 × 2,048 | 16 MB |
| 8,192（LLaMA 2） | 8,192 × 8,192 | 256 MB |
| 32,768（GPT-4 Turbo） | 32,768 × 32,768 | 4 GB |
| 128,000（Claude 3） | 128K × 128K | 64 GB |
| 1,000,000（Gemini） | 1M × 1M | 4 TB |

这种平方级的增长，是 Transformer 模型**最根本的瓶颈**。

> 📌 **中文版注**：表里模型对应的上下文长度是原作者举例用的，和各模型的实际上下文长度不完全一致（比如 GPT-4 Turbo 实际是 128K）。内存一列只是「完整存下一个注意力矩阵」的估算，实际推理用 Flash Attention 等技术时并不会真的存下整个矩阵。

### 解决办法

| 方法 | 怎么做 | 提速 |
|---|---|---|
| **Flash Attention** | 优化显存访问方式，把多个计算合并成一个核函数 | 2-4 倍 |
| **稀疏注意力** | 只关注 √n 个 token（局部 + 全局） | 10-100 倍 |
| **滑动窗口** | 只关注最近 W 个 token（Mistral） | 线性 O(n) |
| **环形注意力（Ring Attention）** | 把序列切开，环形分布到多张 GPU 上 | 随 GPU 数量扩展 |
| **Mamba / SSM** | 用状态空间模型完全替代注意力 | 线性 O(n) |

大多数现代大模型都用 **Flash Attention**（Dao 等，2022）。它不改变数学，只是通过合并核函数和分块计算，让计算和显存访问的效率大幅提高。

---

## 第 7 部分：完整的多头注意力代码

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class MultiHeadAttention(nn.Module):
    """
    做什么：带 RoPE 和因果掩码的多头自注意力。

    为什么：没有注意力，Transformer 就没用了。正是这个机制，
           让每个 token 能「看一眼」其他所有 token，
           并判断理解当前语境时每个 token 有多重要。

           每个注意力头要做的事：
           1. 把输入投影到 Query、Key、Value 空间
           2. 算 Q·K^T / sqrt(d_k) → 每个 query 和每个 key 有多匹配
           3. 加因果掩码 → 不许偷看未来的 token
           4. Softmax → 把分数变成概率分布
           5. 对 Value 加权求和 → 得到带上下文的表示

           多个头并行做这件事，每个头就能专门学一种语言规律。
    """

    def __init__(self, d_model: int, num_heads: int, dropout: float = 0.1):
        """
        参数：
            d_model：  嵌入的总维度（GPT-2 small 是 768）
            num_heads：并行的注意力头数量（比如 12）
            dropout：  随机把注意力权重置零的概率

        为什么：d_model 必须能被 num_heads 整除，因为每个头
               处理 d_model/num_heads 个维度（GPT-2 small 是 64）。
               先拆开再拼回去，既能让各个头各有专长，
               总参数量又和一个大头一样。
        """
        super().__init__()

        # 做什么：检查头数能整除模型维度
        assert d_model % num_heads == 0, (
            f"d_model ({d_model}) must be divisible by num_heads ({num_heads}). "
            f"This ensures each head has equal dimension."
        )

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads  # 768/12 = 每个头 64 维
                                               # 为什么：64 是个「甜点」，
                                               # 足够表达意思，
                                               # 又小到算起来高效

        # ===== QKV 投影 =====
        # 做什么：用一个大线性层，一次性把输入投影成 Q、K、V
        # 为什么：3 个独立的 Linear(768→768) = 3 次矩阵乘法。
        #        合成一个 Linear(768→2304) = 1 次更大的矩阵乘法。
        #        在 GPU 上，1 个大操作比 3 个小操作快得多，
        #        因为并行度更好、启动核函数的次数更少。
        #        形状：[d_model, 3 * d_model] = [768, 2304]
        self.qkv_proj = nn.Linear(d_model, 3 * d_model, bias=False)

        # ===== 输出投影 =====
        # 做什么：把拼接后的各头输出投影回 d_model
        # 为什么：拼接后形状是 [batch, seq, d_model]，但每个头的输出
        #        都是各算各的。这个线性层把各个头的信息**混合**起来，
        #        让它们互相交流。
        #        没有它，各个头就各自孤立，像 12 个从不交流的专家。
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        # ===== RoPE（旋转位置编码） =====
        # 做什么：只对 Q 和 K 施加基于旋转的位置编码
        # 为什么：RoPE 把位置信息编码进 Q 和 K，让点积 Q·K
        #        自然地取决于**相对**位置。
        #        我们按 head_dim（而不是 d_model）来施加，因为每个头
        #        都需要在自己的子空间里有位置信息。
        #        V 不加 RoPE，因为 value 承载的是内容而不是位置，
        #        位置只用来决定关注**哪些** value，
        #        和 value 本身无关。
        self.rotary = RotaryPositionalEmbedding(self.head_dim)

        # ===== Dropout =====
        # 做什么：训练时随机把一些注意力权重置零
        # 为什么：没有 dropout，模型可能变得过度自信：
        #        总是一个 token 霸占注意力，忽略其他可能有用的上下文。
        #        Dropout 逼着模型学会多套注意力模式（备用方案）。
        self.attn_dropout = nn.Dropout(dropout)   # 作用在注意力权重上
        self.resid_dropout = nn.Dropout(dropout)  # 作用在最终输出上

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        做什么：计算多头自注意力。

        输入：  x    [batch, seq_len, d_model]  token 嵌入
                mask [batch, 1, seq, seq]       因果掩码（1=可见，0=遮住）

        输出：       [batch, seq_len, d_model]  带上下文的表示

        前向计算有 8 步，每一步都很关键：
        """
        batch_size, seq_len, _ = x.shape

        # ===== 第 1 步：一次性把输入投影成 Q、K、V =====
        # 做什么：把输入线性变换到 query、key、value 空间
        # 为什么：合并投影在 GPU 上比分 3 次快。
        #        之后形状是 [batch, seq, 3*d_model]，最后一维里
        #        先是 Q 的值，然后是 K，再然后是 V。
        qkv = self.qkv_proj(x)               # [batch, seq, 3 * d_model]

        # ===== 第 2 步：变形，把「头」这个维度露出来 =====
        # 做什么：把 3*d_model 拆成 Q、K、V，再拆成各个头
        # 为什么：并行计算需要 [batch, num_heads, seq, head_dim] 的形状。
        #        reshape + permute 两个高效操作就能做到，不用复制数据。
        #
        # 变形：[batch, seq, 3, heads, head_dim]
        # 再换维度顺序：[3, batch, heads, seq, head_dim]
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)    # [3, batch, heads, seq, head_dim]

        # 做什么：把三个投影拆出来
        q = qkv[0]  # Query：[batch, heads, seq, head_dim]「我在找什么」
        k = qkv[1]  # Key：  [batch, heads, seq, head_dim]「我能拿来匹配的东西」
        v = qkv[2]  # Value：[batch, heads, seq, head_dim]「我实际的内容」

        # ===== 第 3 步：施加旋转位置编码 =====
        # 做什么：按位置对应的角度旋转 Q 和 K
        # 为什么：旋转之后，点积 q_i · k_j 取决于 cos(i-j) 和 sin(i-j)，
        #        也就是 token i 和 j 之间的**相对**距离。这正是我们想要的：
        #        注意力应该关心「这两个 token 隔多远」，
        #        而不是「它们的绝对位置是多少」。
        q = self.rotary(q, seq_len)
        k = self.rotary(k, seq_len)

        # ===== 第 4 步：算注意力分数（Q · K^T） =====
        # 做什么：每个 query token 和每个 key token 算点积
        # 为什么：点积衡量的是余弦相似度（如果向量已经归一化）。
        #        点积越大 = query「想要」的正是 key「提供」的。
        #
        #        形状：[batch, heads, query_seq, key_seq]
        #        attn_scores[b, h, i, j] = token i 对 token j 的关注程度
        #
        #        **除以 sqrt(head_dim)**：这对稳定训练至关重要。
        #        不除的话，点积的方差会随 d_k 增大，
        #        softmax 变得太「尖」→ 梯度消失 → 模型学废了。
        #        数学推导见上面第 4 部分。
        attn_scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # ===== 第 5 步：加因果掩码，不许偷看未来 =====
        # 做什么：把对未来 token 的注意力分数设成 -infinity
        # 为什么：训练时，模型要根据 tokens[0..i] 预测 token[i+1]。
        #        如果 token[i] 能看到 token[i+1]，就相当于
        #        先看了答案再做题，这是作弊。
        #
        #        -infinity → softmax 之后 e^(-inf) = 0.0 = 完全不关注
        #
        #        掩码是下三角的：
        #        Token 0 → 能看 [0]        （只有自己）
        #        Token 1 → 能看 [0, 1]     （自己 + 前一个）
        #        Token 2 → 能看 [0, 1, 2]  （自己 + 前面所有）
        #        Token 3 → 能看 [0, 1, 2, 3]
        if mask is not None:
            attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))

        # ===== 第 6 步：Softmax，分数变成注意力权重 =====
        # 做什么：把原始分数转成在所有 key 上的概率分布
        # 为什么：softmax(scores)[j] = e^score[j] / sum(e^score[k] 对所有 key 求和)
        #        这样所有权重都：
        #        - 是正数（e^x 永远大于 0）
        #        - 加起来等于 1.0（标准的概率分布）
        #        - 可导（梯度能穿过它）
        #
        #        softmax 作用在**最后一维**（dim=-1）上，
        #        也就是 key 那一维，所以每个 query 都会得到一个
        #        在它能看到的所有 key 上的分布。
        attn_weights = F.softmax(attn_scores, dim=-1)
        attn_weights = self.attn_dropout(attn_weights)

        # ===== 第 7 步：对 value 加权求和 =====
        # 做什么：按注意力权重把 value 向量混合起来
        # 为什么：注意力真正「发生」就在这一步。每个 query token
        #        得到一个**新**向量，它是所有可见 value 向量的加权混合。
        #
        #        对 token j 关注度高 → V_j 影响大
        #        对 token j 关注度低 → V_j 影响小
        #
        #        结果是「带上下文的」：每个 token 现在都「知道」了
        #        序列里其他相关 token 的信息。
        #
        #        [batch, heads, seq, seq] @ [batch, heads, seq, head_dim]
        #        → [batch, heads, seq, head_dim]
        attn_output = attn_weights @ v

        # ===== 第 8 步：合并各个头并投影 =====
        # 做什么：把所有头的输出合成每个 token 一个 d_model 向量
        # 为什么：现在是：[batch, heads, seq, head_dim]
        #        需要的是：[batch, seq, d_model]
        #
        #        transpose 交换 heads 和 seq：
        #        [batch, seq, heads, head_dim]
        #        reshape 把 heads×head_dim 展平：
        #        [batch, seq, d_model]
        #
        #        最后的线性投影让信息在各个头之间流动，
        #        每个头的发现都能影响合并后的表示。
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, self.d_model)

        output = self.out_proj(attn_output)   # 把各个头混合起来
        output = self.resid_dropout(output)   # 正则化

        return output


def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    """
    做什么：生成因果（下三角）注意力掩码。
    为什么：训练时不让 token 注意到未来的 token。

    seq_len=6 时长这样：
        [[✓, ✗, ✗, ✗, ✗, ✗],     Token 0（第一个词）
         [✓, ✓, ✗, ✗, ✗, ✗],     Token 1
         [✓, ✓, ✓, ✗, ✗, ✗],     Token 2
         [✓, ✓, ✓, ✓, ✗, ✗],     Token 3
         [✓, ✓, ✓, ✓, ✓, ✗],     Token 4
         [✓, ✓, ✓, ✓, ✓, ✓]]     Token 5（最后一个词，什么都能看）

    ✓ = 这个位置可见（1.0）
    ✗ = 这个位置被遮住（0.0，在注意力里变成 -inf）

    变形成 [1, 1, seq_len, seq_len]，以便在下面两个维度上广播：
    - batch 维（所有 batch 用同一个掩码）
    - head 维（所有头用同一个掩码，没有哪个头能看到未来）
    """
    mask = torch.tril(torch.ones(seq_len, seq_len, device=device))
    return mask.view(1, 1, seq_len, seq_len)
```

> 📌 **中文版注**：原文第 7 步注释里的形状写成了 `[batch, heads, seq, head_dim] @ [batch, heads, seq, head_dim]`，实际左边的注意力权重是 `[batch, heads, seq, seq]`，这里已按实际形状改正。

---

## 第 8 部分：模型实际「看到」了什么

### 注意力热力图

对句子 **"The cat sat on the mat because it was comfortable"**（猫坐在垫子上，因为它很舒服），一个训练好的模型的注意力大概是这样：

```
         The  cat  sat  on  the  mat  because  it  was  comfortable
The      ████ ░░░░ ░░░░ ░░░░ ░░░░ ░░░░ ░░░░      ░░░░ ░░░░ ░░░░
cat      ████ ████ ░░░░ ░░░░ ░░░░ ░░░░ ░░░░      ░░░░ ░░░░ ░░░░
sat      ░░░░ ████ ████ ░░░░ ░░░░ ░░░░ ░░░░      ░░░░ ░░░░ ░░░░
on       ░░░░ ░░░░ ████ ████ ░░░░ ░░░░ ░░░░      ░░░░ ░░░░ ░░░░
the      ░░░░ ░░░░ ░░░░ ████ ████ ░░░░ ░░░░      ░░░░ ░░░░ ░░░░
mat      ░░░░ ░░░░ ░░░░ ░░░░ ████ ████ ░░░░      ░░░░ ░░░░ ░░░░
because  ░░░░ ░░░░ ░░░░ ░░░░ ░░░░ ████ ████      ░░░░ ░░░░ ░░░░
it       ░░░░ ░░░░ ░░░░ ░░░░ ░░░░ ████ ░░░░      ████ ░░░░ ░░░░
was      ░░░░ ░░░░ ░░░░ ░░░░ ░░░░ ░░░░ ████      ████ ████ ░░░░
comfort. ░░░░ ░░░░ ░░░░ ░░░░ ░░░░ ░░░░ ░░░░      ░░░░ ████ ████
                                         ↑
                        "it" 对 "mat" 的注意力很强
                        （在解析代词指的是谁）
```

注意这几个规律：
1. **对角线很强**：每个词都很关注自己（你总得知道自己是什么意思）
2. **代词指代**：「it」关注「mat」（模型正确找到了指代对象）
3. **因果结构**：只有左下三角有值，右上角全是零

---

## 第 9 部分：注意力的各种变体（超出本书实现的部分）

| 变体 | 做什么 | 谁在用 |
|---|---|---|
| **自注意力** | Q、K、V 都来自同一个输入（就是本章的代码） | 所有 GPT 模型 |
| **交叉注意力** | Q 来自解码器，K、V 来自编码器 | 最初的 Transformer、T5 |
| **分组查询注意力（GQA）** | KV 头比 Q 头少 | LLaMA 2 70B、Mistral |
| **多查询注意力（MQA）** | 所有 Q 头共用一个 KV 头 | PaLM、Gemini |
| **Flash Attention** | 合并后的 CUDA 核函数，给 O(n²) 计算提速 | 大多数生产环境的大模型 |
| **滑动窗口** | 只关注最近 W 个 token | Mistral 7B |
| **稀疏注意力** | 局部 + 跨步模式组合 | Longformer、BigBird |

---

## 注意力流程图

```mermaid
graph TD
    subgraph 输入
        X["输入嵌入<br/>batch x seq x 768"]
    end

    subgraph 投影
        P["QKV 投影<br/>768 → 2304"]
        S["拆成多个头<br/>Q、K、V 各为：batch x 12 x seq x 64"]
    end

    subgraph 位置
        R["施加 RoPE<br/>（按位置角度旋转 Q 和 K）"]
    end

    subgraph 打分
        D["Q · K^T / sqrt(64)<br/>batch x 12 x seq x seq<br/>每个格子 = 相关度分数"]
        M["+ 因果掩码<br/>（上三角 → -inf）"]
        SM["Softmax<br/>（分数 → 概率）"]
    end

    subgraph 混合
        WV["对 V 加权求和<br/>batch x 12 x seq x 64"]
    end

    subgraph 输出
        C["拼接各头<br/>12 x 64 = 768"]
        O["输出投影<br/>768 → 768"]
    end

    X --> P --> S --> R --> D --> M --> SM --> WV --> C --> O

    style X fill:#1565c0,stroke:#0d47a1,color:#ffffff
    style D fill:#f9a825,stroke:#f57f17,color:#000000
    style SM fill:#e65100,stroke:#bf360c,color:#ffffff
    style O fill:#2e7d32,stroke:#1b5e20,color:#ffffff
```

---

## 总结：注意力清单

对位置 `i` 上的每个 token，注意力会：

- [x] 生成一个 **Query**（「我在找什么？」）
- [x] 给每个 token 生成一个 **Key**（「我能提供什么？」）
- [x] 给每个 token 生成一个 **Value**（「我实际的内容」）
- [x] 对所有可见的 token j ≤ i 计算 **Q_i · K_j**
- [x] 乘以 **1/√d_k** 做缩放（防止梯度消失）
- [x] 遮住未来的 token（j > i → -inf）
- [x] 做 **softmax**（转成概率分布）
- [x] 计算 **value 的加权和**（得到带上下文的表示）
- [x] **多个头并行**做这件事（各学一种语言规律）
- [x] 把各个头拼接起来，再投影回 **d_model**
- [x] 加上 **dropout** 做正则化
- [x] 通过**残差连接**返回输出（由 TransformerBlock 负责）

---

**上一章：**[第 4 章：位置编码](04_positional_encoding.md)
**下一章：**[第 6 章：Transformer 块](06_transformer_block.md)

---

<sub>本章译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
