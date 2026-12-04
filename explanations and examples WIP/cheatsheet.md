# 速查表：一页看全所有关键数字

## 模型规模

| 模型 | 层数 | d_model | 头数 | 每头维度 | 参数量 |
|---|---|---|---|---|---|
| Tiny（我们的默认配置） | 4 | 256 | 4 | 64 | 17.1M |
| GPT-2 Small | 12 | 768 | 12 | 64 | 124M |
| GPT-2 Medium | 24 | 1024 | 16 | 64 | 350M |
| GPT-2 Large | 36 | 1280 | 20 | 64 | 774M |
| GPT-3 1.3B | 24 | 2048 | 32 | 64 | 1.3B |
| GPT-3 6.7B | 32 | 4096 | 32 | 128 | 6.7B |
| GPT-3 175B | 96 | 12288 | 96 | 128 | 175B |
| LLaMA 7B | 32 | 4096 | 32 | 128 | 7B |
| LLaMA 13B | 40 | 5120 | 40 | 128 | 13B |
| LLaMA 70B | 80 | 8192 | 64 | 128 | 70B |

> 📌 **中文版注：** 补两个国内常用的开源模型做对照（数据来自各自 Hugging Face 上的 config.json）：
>
> | 模型 | 层数 | d_model | 查询头数 / KV 头数 | 每头维度 | 参数量 |
> |---|---|---|---|---|---|
> | Qwen2.5-0.5B | 24 | 896 | 14 / 2 | 64 | 0.5B |
> | Qwen2.5-7B | 28 | 3584 | 28 / 4 | 128 | 7B |
>
> 另外，GPT-3 论文表 2.1 里 1.3B 那一档写的是 24 个头、每头 128 维，和上表的 32 头、64 维不一样，以论文为准。
>
> 「KV 头数」比查询头数少，用的是分组查询注意力（GQA），LLaMA 2 70B 也是这样（64 个查询头、8 个 KV 头）。表里的 Tiny 是 17.1M，这是用 GPT-2 那 5 万词表算的；换成[中文版新增章节](../chinese/README.md)里 8000 词表的中文分词器，同样的结构只有约 620 万参数，省下的几乎全是词嵌入。

## 参数量公式

对于我们这个带 SwiGLU、做了权重共享的模型：

```
Embedding:        vocab_size × d_model
Per block QKV:    3 × d_model × d_model
Per block Output: d_model × d_model
Per block SwiGLU: 3 × d_model × (4 × d_model)
Per block Norms:  2 × d_model
LM Head:          0 (weight tied with embedding)
```

对应 GPT-2 Small 的规模（768 维、12 层、50257 词表）：
```
152M total = 38.6M (embedding) + 113.3M (12 blocks) + 768 (norm)
```

> 📌 **中文版注：** 这里算出 152M，比 GPT-2 Small 官方的 124M 多，是因为 SwiGLU 有三个矩阵（3 × d × 4d），原版 GPT-2 的前馈层只有两个（2 × d × 4d）。每层多出 4 × 768² ≈ 2.4M，12 层就多了约 28M。

## 训练超参数

| 参数 | 我们的默认值 | 常见范围 | 说明 |
|---|---|---|---|
| 学习率 | 3e-4 | 1e-5 到 5e-4 | 微调时调低（1e-5 到 5e-5） |
| 权重衰减 | 0.1 | 0.01 到 0.3 | 只作用在 2 维及以上的参数上，不碰归一化层和偏置 |
| Betas | (0.9, 0.95) | : | LLaMA 的默认值，不用改 |
| Epsilon | 1e-8 | : | 基本不需要调 |
| 预热步数 | 2000 | 500 到 5000 | 约占总步数的 5% |
| 最大步数 | 100K | 看数据量 | 数据越多，步数越多 |
| 批大小 | 8（× 4 梯度累积） | 显存装得下就尽量大 | 等效批大小 = 32 |
| 梯度裁剪 | 1.0 | 0.5 到 2.0 | 1.0 是标准做法 |
| Dropout | 0.1 | 0.0 到 0.3 | 越高正则化越强 |

> 📌 **中文版注：** LLaMA 论文里用的 epsilon 是 1e-5，不是 1e-8（详见 [AdamW 专题](adamw.md)的中文版注）。

## 采样参数

| 参数 | 默认值 | 用法 |
|---|---|---|
| temperature | 0.8 | 通用值。调低更集中（0.3-0.5），调高更有创意（1.2-1.5） |
| top_k | 50 | 去掉离谱的词。0 = 不启用 |
| top_p | 0.9 | 自适应截断。1.0 = 不启用 |
| max_new_tokens | 100 | 看任务。写故事就长一点，回答问题就短一点 |

## 关键公式

### 词嵌入
```
output = self.embed(token_ids)
No scaling with RoPE (LLaMA convention)
```
（用了 RoPE 就不再乘缩放系数，这是 LLaMA 的惯例。）

### RoPE 旋转角
```
θ_i = p / (10000^(2i / d_head))
cos_cached = cos(θ_i)  for all p and i
sin_cached = sin(θ_i)  for all p and i
x_rotated = x * cos + rotate_half(x) * sin
```

### 注意力
```
Q = input @ W_q   [batch, heads, seq, head_dim]
K = input @ W_k   [batch, heads, seq, head_dim]
V = input @ W_v   [batch, heads, seq, head_dim]

Q_rot = RoPE(Q, seq_len)
K_rot = RoPE(K, seq_len)

scores = Q_rot @ K_rot^T / sqrt(head_dim)   [batch, heads, seq, seq]
scores = masks(scores)                        (causal: upper triangle = -inf)
weights = softmax(scores, dim=-1)              (row sum = 1.0)
output = weights @ V                          [batch, heads, seq, head_dim]

concat heads → [batch, seq, d_model]
output = concat @ W_o
```
（因果掩码把上三角设成 -inf；softmax 之后每行加起来等于 1。）

### RMSNorm
```
rms = sqrt(mean(x^2) + eps)
output = x / rms * weight
```

### SwiGLU 前馈层
```
h = SiLU(input @ W1)     [batch, seq, 4×d_model]
g = input @ W2           [batch, seq, 4×d_model]
output = (h * g) @ W3     [batch, seq, d_model]
```

### 交叉熵损失
```
loss = -log(P_model(true_token))
For random model: loss ≈ ln(vocab_size) = ln(50257) ≈ 10.82
```
（随机初始化的模型，loss 约等于 ln(词表大小)。）

> 📌 **中文版注：** 这个起点随词表变。用中文版的 8000 词表分词器，起始 loss 是 ln(8000) ≈ 8.99；Qwen2.5 的约 15 万词表则是 ln(151665) ≈ 11.93。不同分词器的 loss 不能直接比大小。

### AdamW 更新
```
momentum = β1 × momentum + (1 - β1) × gradient
velocity = β2 × velocity + (1 - β2) × gradient^2

m_hat = momentum / (1 - β1^step)
v_hat = velocity / (1 - β2^step)

weight = weight * (1 - lr * weight_decay)     (decoupled)
weight = weight - lr * m_hat / (sqrt(v_hat) + ε)
```

### 余弦预热学习率
```
if step < warmup:
    lr = max_lr * step / warmup
else:
    progress = (step - warmup) / (total - warmup)
    lr = min_lr + (max_lr - min_lr) * 0.5 * (1 + cos(π * progress))
```

### 梯度裁剪
```
total_norm = sqrt(Σ grad_i^2)
if total_norm > max_norm:
    scale = max_norm / total_norm
    grad_i *= scale for all i
```

## 显存需求（估算）

| 模型规模 | bfloat16 权重 | 优化器（AdamW） | 合计（不含批数据） |
|---|---|---|---|
| 17M（tiny） | 34 MB | 136 MB | 170 MB |
| 152M（GPT-2 small） | 304 MB | 1.2 GB | 1.5 GB |
| 7B（LLaMA） | 14 GB | 56 GB | 70 GB |
| 70B（LLaMA） | 140 GB | 560 GB | 700 GB |

优化器状态 = 2 × 参数量 × 4 字节（float32）。梯度 = 参数量 × 4 字节。
训练总显存 ≈ 2×权重 + 2×优化器 + 梯度 + 激活值。
权重用 bfloat16 时：完整训练约每个参数 8 字节。

> 📌 **中文版注：** 原文这几处数字对不上。按它自己的算法，bf16 权重 2 字节 + 两份 float32 优化器状态 8 字节 + float32 梯度 4 字节，已经是每参数 14 字节，再加上混合精度通常保留的 float32 主权重 4 字节，常见的估法是每参数 16 字节左右（不含激活值）。所以表里的「合计」只算了权重和优化器，没算梯度，7B 模型完整训练实际要 100 GB 以上。这也是为什么普通人微调 7B 模型基本都用 LoRA 或 QLoRA。

## 张量形状约定

| 组件 | 输入形状 | 输出形状 |
|---|---|---|
| 分词器 | 文本 | [batch, seq] |
| 词嵌入 | [batch, seq] | [batch, seq, d_model] |
| RoPE | [batch, heads, seq, head_dim] | 不变 |
| 注意力（内部 Q/K/V） | [batch, heads, seq, head_dim] | 不变 |
| 注意力（对外） | [batch, seq, d_model] | [batch, seq, d_model] |
| RMSNorm | [batch, seq, d_model] | 不变 |
| SwiGLU | [batch, seq, d_model] | 不变 |
| TransformerBlock | [batch, seq, d_model] | 不变 |
| LM Head | [batch, seq, d_model] | [batch, seq, vocab_size] |
| 损失 | logits + 目标 | 标量 |

## loss 到多少算好

```
10.8: Random. Model knows nothing
9.0:  Starting to learn word frequencies
7.0:  Learning basic grammar
5.0:  Coherent phrases emerging
3.0:  Decent sentences. Still makes mistakes
2.0:  Good model. Plausible text
1.5:  Very good. Near production quality
<1.0: Overfitting or memorization (on small datasets)
```

| loss | 含义 |
|---|---|
| 10.8 | 随机水平，模型什么都不会 |
| 9.0 | 开始学会词频 |
| 7.0 | 在学基本语法 |
| 5.0 | 开始出现通顺的短语 |
| 3.0 | 句子像样了，但还会出错 |
| 2.0 | 不错的模型，文本看起来合理 |
| 1.5 | 很好，接近可用水平 |
| <1.0 | 过拟合或者在背数据（小数据集上） |

> 📌 **中文版注：** 这张表是按 GPT-2 分词器、英文数据给的经验值。换成中文分词器后，一个 token 平均装的字数不同，同样的 loss 对应的水平也不同，只能当大致参考。

## 数据集规模

| 数据集 | 文档数 | Token 数 | 大小 |
|---|---|---|---|
| WikiText-103 | 28,475 | 103M | 516 MB |
| BookCorpus | 约 11,000（本书） | 985M | 5 GB |
| C4 | 364M | 156B | 305 GB |
| The Pile | : | 825B | 825 GB |

> 📌 **中文版注：** 中文数据可以从这些开始：[中文维基（pleisto/wikipedia-cn-20230720-filtered）](https://huggingface.co/datasets/pleisto/wikipedia-cn-20230720-filtered)，中文版新增章节用的就是它，约 25 万篇，几百 MB，适合练手；更大的有智源的 [WuDaoCorpora](https://data.baai.ac.cn/)、[SkyPile-150B](https://huggingface.co/datasets/Skywork/SkyPile-150B) 等。国内下载 Hugging Face 数据集记得先设 `HF_ENDPOINT=https://hf-mirror.com`。

## 常见报错

| 报错 | 意思 |
|---|---|
| `CUDA out of memory` | 批太大或模型太大。调小批大小，或者用梯度累积 |
| `nan in loss` | 学习率太高或梯度爆炸。调低学习率，或者加梯度裁剪 |
| `loss = 10.82` | 模型还是随机的。第 0 步正常；如果一直不降，检查优化器和损失函数 |
| `size mismatch` | 形状错了。检查 batch/seq/head 各个维度，reshape/permute 最容易出错 |
| `weights_only load failed` | PyTorch 2.6 起，加载带自定义类的检查点要传 `weights_only=False` |

> 📌 **中文版注：** 国内常见的还有两个：`pip install torch` 很慢或超时，换清华源 `-i https://pypi.tuna.tsinghua.edu.cn/simple`（CUDA 版 torch 仍需按 PyTorch 官网给的命令装）；`from_pretrained` 或 `load_dataset` 连不上 huggingface.co，设 `HF_ENDPOINT=https://hf-mirror.com`。

## 仓库里的关键文件

```
📦 how-to-train-your-gpt/
├── main.py                         ← Single file training. Run this.
├── requirements.txt                ← Dependencies
├── chapters/                       ← 12 chapter textbook
├── notebooks/                      ← 8 chapter notebooks + attention viz + colab
├── fine-tuning/                    ← 7 files on fine-tuning + LoRA notebook
├── explanations and examples WIP/  ← 18 topic deep dives
│   ├── attention.md                ← Most popular. 363 lines, worked example
│   ├── the_complete_story.md       ← 1166 lines. Everything connected
│   ├── a_tokens_journey.md         ← 301 lines. Follow one sentence
│   └── ... (15 more topics)
└── README.md
```

- `main.py`：单文件训练，直接运行它。
- `chapters/`：12 章教材。
- `notebooks/`：8 章配套 notebook、注意力可视化和 Colab 版。
- `fine-tuning/`：7 篇微调讲解和 LoRA notebook。
- `explanations and examples WIP/`：专题讲解。attention.md 最受欢迎，有完整算例；the_complete_story.md 把所有内容串起来；a_tokens_journey.md 跟着一句话走完全程。

> 📌 **中文版注：** 这个目录树是原作者早先写的，专题现在有 28 篇。中文改编版另外新增了 `chinese/`（用中文语料训练分词器和模型）和 `notebooks/modelscope_train_zh.ipynb`（国内免费 GPU 一键运行），见仓库首页。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
