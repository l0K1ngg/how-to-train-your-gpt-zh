# 注意力：词和词之间怎么"说话"

## 是什么

注意力（Attention）是语言模型读一句话时，用来判断哪些词重要的机制。

想象你在一个很吵的饭局上，十个人同时在说话，你想听清其中一个人。你不会平均地去听每个人，而是更专注于正在跟你说话的那位，对隔着一张桌子的人就没那么上心。大脑会自动把注意力放到要紧的地方。

注意力对词做的是同一件事。模型读一句话时，会同时看到所有词，然后决定每个词要"在意"多少：最在意的词权重最大，最不在意的词权重几乎为零。接着按这些权重把所有词混在一起，得到的就是对当前这个词的新理解，里面带上了其他所有相关词的信息。

## 用在哪里

注意力是每个 Transformer 模型的核心，它在每个 Transformer 块里面，每块跑一次。模型有 12 块，就跑 12 次注意力。每跑一次，词和词之间就更"懂"对方一点。

```
Sentence → Embeddings → [Attention → FFN] × 12 → Output
```

（句子 → 嵌入 → [注意力 → 前馈网络] × 12 → 输出）

> 📌 **中文版注：** 这里的 12 块是 GPT-2 small 的配置。本仓库 `main.py` 默认的 `GPTConfig` 小得多：`d_model=256`、`num_heads=4`、`num_layers=4`，也就是 4 块、每块 4 个头、每个头 64 维。

## 为什么需要它

在注意力出现之前，模型是从左到右一个词一个词地读。读到句子结尾时，开头的内容已经忘得差不多了，就像有人听故事听到最后，忘了开头讲的什么。注意力让模型能同时看到所有词，于是不会遗忘，记忆也不会变淡。

来看一个具体例子：

```
"The cat sat on the mat because it was warm"
```

（猫坐在垫子上，因为它很暖和。）

这里的 *it*（它）指的是什么？人一看就知道是垫子，不是猫。为什么？因为"暖和"是垫子这类东西的属性，而不是在说猫。我们会把 *warm*（暖和）和 *mat*（垫子）连起来，忽略 *cat*（猫）。这个过程我们根本不用想，是自动完成的。

没有注意力的模型从左往右读，读到 *it* 时，*mat* 已经是六个词之前的事了，信号已经变弱，模型记不住，可能会以为 *it* 指的是 *cat*，可这跟 *warm* 放在一起说不通。

有了注意力，*it* 可以回头看前面的每个词。它看到 *mat*，发现 *mat* 和 *warm* 关系紧密；看到 *cat*，发现 *cat* 和 *warm* 关系没那么大。于是它把更多权重放在 *mat* 上，模型就理解对了。

中文里也有一样的问题。比如「小明把书还给了老师，因为他下周要考试」，这个「他」是小明还是老师？要结合「考试」去判断，靠的也是这种"回头看"。

## 什么时候发明的

2017 年的论文 *Attention Is All You Need* 提出了 Transformer。标题口气很大，意思是除了注意力，别的机制（比如循环网络）都不需要了。事实证明他们是对的：2018 年以后的主流大语言模型，几乎全都建立在这套架构上。

> 📌 **中文版注：** 原文说注意力"2017 年才出现"，这里要更正一下。注意力本身更早：2014 年 Bahdanau 等人就在机器翻译的循环网络（RNN）里加入了注意力。2017 年这篇论文的贡献是**去掉循环、只用注意力**（即自注意力 + Transformer），才有了今天的 GPT、Qwen、DeepSeek 这一整类模型。

## 工作原理：一步一步来

我们用三个词和真实的数字走一遍完整例子，每一步计算你都可以跟着算。

### 准备

句子里有三个词，模型给每个词分配了一个四维向量，这些数字表示词义。

```
Word 0 ("I"):    [ 0.5,  0.2, -0.3,  0.8]
Word 1 ("love"): [ 0.1, -0.5,  0.7, -0.2]
Word 2 ("dogs"): [ 0.9,  0.3, -0.1, -0.5]
```

（三个词是 I / love / dogs，即「我 / 爱 / 狗」。）

模型现在想理解 *dogs* 这个词。但它也应该考虑 *I* 和 *love*，因为它们提供了上下文。「我爱狗」和「我怕狗」是两回事，*dogs* 周围的词很重要。

### 第 1 步：给每个词生成三样东西

模型把每个词分别乘以三个学出来的矩阵，得到三个新向量，叫做 Query（查询）、Key（键）和 Value（值）。每个词都有自己的 Q、K、V。

```
Query = "What am I looking for?"
Key   = "What do I have to offer?"
Value = "This is my actual content"
```

（Query = "我在找什么？"；Key = "我能提供什么？"；Value = "我实际的内容"。）

可以把它想成相亲：Query 是你的择偶要求，写着你想找什么样的人；Key 是其他人的个人简介，写着自己有什么。你的要求和谁的简介对得上，你就多关注谁。

做完矩阵乘法，三个词变成：

```
Word    | Query              | Key                | Value
"I"     | [ 0.8,  0.1]      | [ 0.6, -0.3]      | [ 0.4,  0.9]
"love"  | [-0.2,  0.7]      | [ 0.1,  0.5]      | [-0.3,  0.2]
"dogs"  | [ 0.5, -0.4]      | [-0.4,  0.8]      | [ 0.7, -0.1]
```

为了简单，这里每个向量只有两个数。真实模型里每个头一般是 64 个数。

### 第 2 步：给每一对词打分

现在把每个 Query 和每个 Key 做比较，方法是点积。点积衡量两者有多匹配：分数高，说明这个 Query 很想要那个 Key 所提供的东西。

我们来算 *dogs* 对每个词的关注度：

```
dogs looking at I:
  Q_dogs · K_I = (0.5 × 0.6) + (-0.4 × -0.3)
               = 0.30 + 0.12
               = 0.42

dogs looking at love:
  Q_dogs · K_love = (0.5 × 0.1) + (-0.4 × 0.5)
                  = 0.05 + (-0.20)
                  = -0.15

dogs looking at dogs (itself):
  Q_dogs · K_dogs = (0.5 × -0.4) + (-0.4 × 0.8)
                  = -0.20 + (-0.32)
                  = -0.52
```

（依次是 dogs 看 I、dogs 看 love、dogs 看自己。）

分数说明：*dogs* 和 *I* 最匹配（0.42，正数）；和 *love* 一般（-0.15，接近零）；和自己最不匹配（-0.52，明显为负）。

### 第 3 步：缩放分数

把每个分数除以向量维度的平方根。我们的向量是 2 维，根号 2 约等于 1.4。缩放是为了让数字不会太大。

```
Scaled scores: [0.42/1.4, -0.15/1.4, -0.52/1.4]
             = [0.30, -0.11, -0.37]
```

为什么要缩放？向量一大（比如 64 维），不缩放的话分数会很大。分数太大，下一步 softmax 就会走极端：一个词拿走全部注意力，其他词都是零。缩放能让分配保持均衡。

> 📌 **中文版注：** 更准确的理由是：如果 Q 和 K 的每一维都是均值 0、方差 1 的随机数，它们点积的方差正好等于维度 d。除以 √d 之后，方差就回到 1，不管 d 是 2 还是 128，softmax 拿到的分数都在差不多的范围里。

### 第 4 步：加上因果掩码

训练时，每个词只能看到它前面的词，后面的词是被遮住的。就像读书，没翻到下一页，你不知道下一页写什么。

在我们的例子里，*I* 只能看到自己；*love* 能看到 *I* 和自己；*dogs* 三个都能看到。应该遮住的位置，分数设成负无穷，经过下一步之后，负无穷会变成 0，这些词就被完全忽略了。

```
I can see:    [I, hidden, hidden]
love can see: [I, love, hidden]
dogs can see: [I, love, dogs]
```

（hidden 表示被遮住。）

### 第 5 步：把分数变成百分比（softmax）

softmax 把分数变成加起来等于 100% 的百分比，这就是注意力权重。

```
For dogs looking at all words:
Scores: [0.30, -0.11, -0.37]

Step 1 : Take e to the power of each score:
         e^0.30 = 1.35
         e^-0.11 = 0.90
         e^-0.37 = 0.69

Step 2 : Sum them up:
         1.35 + 0.90 + 0.69 = 2.94

Step 3 : Divide each by the sum:
         1.35 / 2.94 = 0.46  (46 percent attention to I)
         0.90 / 2.94 = 0.31  (31 percent to love)
         0.69 / 2.94 = 0.23  (23 percent to itself)

Final attention weights for dogs: [0.46, 0.31, 0.23]
```

（三小步：对每个分数取 e 的幂、求和、各自除以总和。结果是 dogs 对 I、love、自己的权重分别为 46%、31%、23%。）

读到 *dogs* 时，模型把 46% 的注意力放在 *I* 上，31% 放在 *love* 上，23% 放在 *dogs* 自己身上。

### 第 6 步：用注意力权重混合 Value

有了权重，就用它们来混合各个词的 Value 向量。越在意的词，它的 Value 乘的权重越大。

```
New representation of dogs = (0.46 × Value of I)
                            + (0.31 × Value of love)
                            + (0.23 × Value of dogs)

= 0.46 × [0.4, 0.9] + 0.31 × [-0.3, 0.2] + 0.23 × [0.7, -0.1]

= [0.184, 0.414] + [-0.093, 0.062] + [0.161, -0.023]

= [0.252, 0.453]
```

*dogs* 的新向量是 [0.252, 0.453]。它不再只是 *dogs* 本身的意思，而是按重要程度掺进了 *I* 和 *love* 的信息。*dogs* 现在知道了周围有哪些词，它有了上下文。

## 完整的注意力矩阵

下面是三个词做完注意力后各自"看到"的东西。每一行是一个词，每一列是这个词关注的对象。

```
           I       love    dogs
I         1.00    0.00    0.00     ← I can only see itself
love      0.45    0.55    0.00     ← love sees I and itself
dogs      0.46    0.31    0.23     ← dogs sees all three
```

（右侧注释：I 只能看到自己；love 能看到 I 和自己；dogs 三个都能看到。）

右上角全是 0，这就是因果掩码在起作用：没有哪个词能看到未来。模型正是这样学会在不作弊的前提下预测下一个词。

> 📌 **中文版注：** 原文 love 这一行的数字算错了。用上面的表重新算：Q_love · K_I = (-0.2×0.6) + (0.7×-0.3) = -0.33，Q_love · K_love = (-0.2×0.1) + (0.7×0.5) = 0.33；除以 √2 后是 [-0.23, 0.23]，softmax 得到 **[0.39, 0.61]**，不是 [0.45, 0.55]。结论不变：love 更关注自己。

## 多头注意力

为什么只算一次注意力？语言有很多层面，需要不同类型的注意力：一个头可能专注语法，一个头专注语义，还有一个头专门判断两个词是不是指同一个东西。

在 GPT-2 small 这样的模型里，注意力会并行做 12 次，每次用不同的 Q、K、V 矩阵，每个头各有专长，最后再把 12 个头的结果拼回一起。

```
Input → Head 1: grammar focus     ↘
        Head 2: meaning focus     →  Combine → Output
        Head 3: pronoun resolution ↗
        ...
        Head 12: positional focus
```

（各个头分别侧重语法、语义、代词指代……位置，最后合并输出。）

每个头在更小的空间里工作。模型是 768 维、12 个头的话，每个头就是 64 维。这就像 12 位专家，透过各自的镜片看同一段文字，最后汇总意见。

> 📌 **中文版注：** "这个头管语法、那个头管代词"是为了好懂的比喻，头的分工是训练中自己形成的，没人去指定，而且很多头的作用很难说清。另外本仓库的 `MultiHeadAttention` 会在算分数之前给 Q 和 K 加上 RoPE 旋转位置编码（见 [rope.md](rope.md)），所以位置信息是直接编进注意力里的。

## 一个能直接跑的小例子

```python
import torch
import torch.nn.functional as F
import math

# 三个词，每个词 4 维
words = torch.tensor([[
    [0.5,  0.2, -0.3,  0.8],   # I
    [0.1, -0.5,  0.7, -0.2],   # love
    [0.9,  0.3, -0.1, -0.5],   # dogs
]])

# 随机生成 Q K V 矩阵（正常情况下是学出来的）
d_model = 4
W_q = torch.randn(d_model, d_model)
W_k = torch.randn(d_model, d_model)
W_v = torch.randn(d_model, d_model)

# 投影得到 Q K V
Q = words @ W_q
K = words @ W_k
V = words @ W_v

print("Query vectors:")
print(Q)
print()

# 计算注意力分数
head_dim = 4
scores = (Q @ K.transpose(-2, -1)) / math.sqrt(head_dim)

# 构造因果掩码
seq_len = 3
mask = torch.tril(torch.ones(seq_len, seq_len))
mask = mask.view(1, 1, seq_len, seq_len)
scores = scores.masked_fill(mask == 0, float('-inf'))

# softmax 得到权重
weights = F.softmax(scores, dim=-1)

# 用权重加权 Value
output = weights @ V

print("Attention weights:")
print(weights)
print()

print("Output (context aware representations):")
print(output)
print()

print("The first row shows Token 0 attending only to itself.")
print("The last row shows Token 2 attending to all three tokens.")
```

> 📌 **中文版注：** 矩阵是随机的，每次运行结果都不一样，想复现可以在开头加一行 `torch.manual_seed(0)`。掩码被 `view` 成了 4 维，和 3 维的 `scores` 广播后，输出会多出一维（形状 `[1, 1, 3, 3]`），不影响看结果。实际项目里可以直接用 PyTorch 自带的 `F.scaled_dot_product_attention(Q, K, V, is_causal=True)`，一行完成缩放、掩码、softmax 和加权，还会自动选更快的实现（见 [flash_attention.md](flash_attention.md)）。

## 整体来看

注意力就像给每个词发了一支手电筒。每个词用手电照向其他词，照得越亮，说明越关注。照向哪里，是模型在训练中学会的。训练得足够多以后，它就知道代词应该照亮它指代的名词，动词应该照亮它的主语，形容词应该照亮它修饰的名词。

这就是注意力成为现代 AI "秘方"的原因：它让词与词相互理解，而不是各自孤立。一句话不再只是按顺序排开的一串词，而是一张互相连接的网。

## 需要记住的

每个词都会生成一个 Query、一个 Key 和一个 Value。一个词的 Query 去和所有词的 Key 比较，匹配分数变成注意力权重，再用权重去混合 Value。结果是每个词都得到了新的理解，知道了其他所有相关词的信息。

训练时，词看不到未来，因果掩码把它挡住了。这迫使模型只用前面的内容去预测下一个词，就像别人话说到一半停下来，你会根据前半句去猜后半句。

注意力用多个头并行计算，每个头学一种不同的模式：有的把代词和名词连起来，有的把动词和主语连起来。计算过程中各个头互不交流，只在最后合并。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
