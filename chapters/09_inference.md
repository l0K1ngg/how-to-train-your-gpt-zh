# 第 9 章：推理，让模型开口说话

## 生成和训练有什么不同

| 方面 | 训练 | 推理（生成） |
|---|---|---|
| **目标** | 学会正确预测下一个 token | 真正生成新的文本 |
| **输入** | 完整序列 + 目标 | 只有提示词（没有目标） |
| **Teacher forcing** | 有，直接给出正确答案 | 没有，模型自己生成后面的内容 |
| **前向计算** | 整个序列算一遍 | 每生成**一个**新 token 算一遍 |
| **速度** | 快（批量并行） | 慢（一个 token 一个 token 地来） |
| **因果掩码** | 防止看到未来的 token | 未来的 token 根本还不存在 |
| **Dropout** | 开着（为了正则化） | 关掉（为了输出确定） |
| **梯度** | 有（要反向传播） | 没有（不再学习） |

## 最朴素的生成循环

最简单的实现（每一步都把所有 token 过一遍）：

```python
for _ in range(max_new_tokens):
    # 每次都把**整个**序列重新算一遍！ ← 浪费！
    logits, _ = model(input_ids)           # 处理全部 token
    next_token = sample(logits[:, -1, :])  # 只用最后一个位置的预测
    input_ids = torch.cat([input_ids, next_token], dim=1)
```

**问题**：等到要加第 501 个 token 时，第 500 个 token 已经被重复处理了 499 次！

## KV Cache：提速最多的一招

### 关键发现

自回归生成时，之前算过的 Key 和 Value 不会变。不管是预测第 1 个还是第 500 个 token，token 0 的 K 和 V 都一样。

**没有 KV Cache**：每一步都重新算**所有** token 的 K 和 V。
**有 KV Cache**：只算**新** token 的 K、V，追加进缓存，旧的直接复用。

```
第 1 步：处理 "The"           → 把 K["The"]、V["The"] 存进缓存
第 2 步：处理 "cat"           → 复用 "The" 的 K、V，算 "cat" 的 K、V
第 3 步：处理 "sat"           → 复用 "The"、"cat" 的 K、V，算 "sat" 的
...
第 500 步：处理 "mat"         → 复用 499 个 token 的 K、V，只算 1 个新的
```

### 能快多少

| 序列长度 | 没有 KV Cache | 有 KV Cache | 提速 |
|---|---|---|---|
| 100 | 5,050 次运算 | 100 次运算 | 50 倍 |
| 500 | 125,250 次运算 | 500 次运算 | 250 倍 |
| 1000 | 500,500 次运算 | 1000 次运算 | 500 倍 |
| 4096 | 830 万次运算 | 4096 次运算 | **2048 倍** |

生成得越长，KV cache 越重要！

> 📌 **中文版注**：这里的「运算次数」是按「要处理多少个 token 的 K、V」粗略估算的。实际中，新 token 仍要和缓存里所有的 K 做注意力计算，所以真实提速没有表里这么夸张，但依然非常可观。

### 内存代价

KV cache 要存 `2 * num_layers * num_heads * seq_len * head_dim` 个浮点数：

GPT-2 small 生成 1000 个 token：
```
2 × 12 × 12 × 1000 × 64 = 18,432,000 个浮点数
= 1843 万 × 4 字节（float32）= 73.7 MB
= 1843 万 × 2 字节（bfloat16）= 36.8 MB
```

小模型还好，但 GPT-3（96 层，96 个头）× 4096 个 token：
```
2 × 96 × 96 × 4096 × 128 = 96.6 亿个浮点数 = 38.6 GB！
```

所以长上下文推理需要巨大的显存，或者省显存的 KV cache 技术。

### KV Cache 的实现思路

```python
# 简化版 KV cache（只展示思路，不是完整实现）
class GPTWithKVCache(GPT):
    def generate_with_cache(self, input_ids, max_new_tokens):
        # 预填充：处理提示词，存下 K、V
        kv_cache = []  # 每层一个 (K, V) 元组的列表

        # 第一次前向：处理完整的提示词
        logits, new_kv = self.forward_with_cache(input_ids, kv_cache=None)
        kv_cache = new_kv  # 存起来以便复用

        for _ in range(max_new_tokens):
            next_token = sample(logits[:, -1, :])
            # 只对**新** token 做前向，复用缓存的 K、V
            logits, new_kv = self.forward_with_cache(
                next_token.unsqueeze(1),  # 只有 1 个新 token！
                kv_cache=kv_cache
            )
            kv_cache = new_kv  # 把新的 K、V 追加进缓存
            input_ids = torch.cat([input_ids, next_token], dim=1)
```

## 采样策略：怎么挑下一个 token

### 贪心采样（temperature = 0）

永远挑那**一个**概率最大的 token。

```
提示词："The cat sat on the"
Logits：[the: 9.2,  a: 8.1,  my: 3.2,  their: 1.1, ...]
                                ↑ 永远挑这个
结果："The cat sat on the mat. The cat sat on the mat. The cat..."  ← 车轱辘话！
```

**问题**：结果是确定的，同样的提示词永远得到同样的输出，而且容易重复。

### Temperature 采样

在 softmax 之前先缩放 logits。温度越低，分布越尖（挑得越有把握）；温度越高，分布越平（越随机）。

```python
# 温度对一个玩具分布的影响：
logits = [2.0, 1.0, 0.5, 0.1]  # 4 个候选 token

# T = 0.5（冷：有把握）：
scaled = [2.0/0.5, 1.0/0.5, 0.5/0.5, 0.1/0.5]  # → [4.0, 2.0, 1.0, 0.2]
probs  = softmax([4.0, 2.0, 1.0, 0.2])          # → [0.86, 0.12, 0.02, 0.00]
# token 0 有 86% 的概率，非常有把握！

# T = 1.0（标准）：
probs = softmax([2.0, 1.0, 0.5, 0.1])           # → [0.56, 0.21, 0.13, 0.10]
# token 0 = 56%，分布比较均衡

# T = 2.0（热：有创意）：
scaled = [2.0/2.0, 1.0/2.0, 0.5/2.0, 0.1/2.0]  # → [1.0, 0.5, 0.25, 0.05]
probs  = softmax([1.0, 0.5, 0.25, 0.05])         # → [0.36, 0.22, 0.22, 0.20]
# 更平了：token 0 只有 36%，token 2 和 3 也有竞争力
```

**同一个提示词，不同温度：**

```
T=0.2（专注）："The capital of France is Paris, which is located in the Île-de-France region."
              （法国首都是巴黎，位于法兰西岛大区。）
T=0.8（均衡）："The capital of France is Paris, a city known for its art, cuisine, and the Eiffel Tower."
              （法国首都是巴黎，一座以艺术、美食和埃菲尔铁塔闻名的城市。）
T=1.5（放飞）："The capital of France is Paris, where baguettes dream of becoming croissants under moonlight."
              （法国首都是巴黎，那里的长棍面包在月光下梦想着变成可颂。）
```

### Top-K 采样

只考虑概率最大的 K 个 token，其余的概率全部设为 0。

```
K=50：只看前 50 个。不错的默认值，能过滤掉明显的胡话。
K=10：过滤得很狠。容易重复，但绝不会胡说。
K=1： 等于贪心（永远挑第 1 名）。
```

### Top-P（核）采样

只考虑累计概率超过 P 的**最小**那一组 token。

```
按概率排好序的 token：[0.45, 0.22, 0.13, 0.08, 0.05, 0.03, 0.02, 0.01, 0.01]

Top-P = 0.9：
  累计：0.45+0.22+0.13+0.08+0.05 = 0.93 > 0.9
  保留前 5 个，其余丢掉。

Top-P = 0.5：
  累计：0.45+0.22 = 0.67 > 0.5
  保留前 2 个。
```

**为什么 Top-P 比 Top-K 好**？Top-P 会跟着模型的把握程度自动调整：
- 模型很有把握：留下的 token 少（分布尖）
- 模型拿不准：留下的 token 多（分布平）

Top-K 不管有没有把握，永远正好留 K 个。

### 束搜索（Beam Search）

不是一次挑一个 token，而是同时保留好几条「束」（候选序列）：

```
束宽 = 3：

第 1 步："The" → 最好的 3 个下一个 token：["cat"(0.3), "dog"(0.2), "man"(0.1)]
第 2 步："The cat" → 最好的 3 个续写：["sat"(0.4), "is"(0.2), "was"(0.15)]
        "The dog" → 最好的 3 个：["ran"(0.35), "is"(0.2), "barked"(0.1)]
        "The man" → 最好的 3 个：["walked"(0.3), "said"(0.25), "is"(0.1)]
        从全部序列里挑总分前 3 的：
        "The cat sat" (0.3×0.4=0.12)、"The dog ran" (0.2×0.35=0.07)、……
```

**束搜索**：输出质量更高，但结果是确定的（每次都一样），而且更慢。常用于翻译，不适合创意写作。

### 重复惩罚

生成时，惩罚已经出现过的 token：

```
对每个候选 token：
  penalty = 1.0  最近没出现过
  penalty = 0.5  最近出现过一次
  penalty = 0.2  最近出现过好几次

logits = logits * penalty
```

这样能防止模型陷入死循环：`"I like cats. I like cats. I like cats..."`

> 📌 **中文版注**：直接把 logits 乘以惩罚系数，对负数 logit 会起反作用（负数乘 0.5 反而变大了）。实际实现（比如 Hugging Face 的 `repetition_penalty`）对正数 logit 除以系数、对负数 logit 乘以系数。这里原文只是示意。

### 对比表

| 策略 | 随机性 | 质量 | 速度 | 适用场景 |
|---|---|---|---|---|
| **贪心**（T=0） | 没有 | 适合事实类 | 快 | 翻译、代码 |
| **Temperature** | 可调 | 看情况 | 快 | 创意写作 |
| **Top-K=50** | 低到中 | 不错的默认值 | 快 | 一般生成 |
| **Top-P=0.9** | 自适应 | 不错的默认值 | 快 | 聊天、对话 |
| **束搜索** | 没有 | 最好 | 慢 3 到 5 倍 | 翻译、摘要 |
| **T=0.7 + Top-P=0.9** | 中等 | 很好 | 快 | 🏆 推荐的默认组合 |

## 完整的推理代码

### 加载检查点

```python
import torch


def load_checkpoint(checkpoint_path: str, device: torch.device):
    """
    做什么：从保存的检查点文件加载训练好的 GPT 模型。
    为什么：训练完我们保存了模型状态。要生成文本，
           就得把这些状态（权重、配置等等）重新加载回来。
    """
    # 做什么：从磁盘读取检查点字典
    # 为什么：map_location 确保加载到正确的设备上（CPU/GPU）
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # 做什么：按保存的配置重建模型
    model = GPT(checkpoint["config"])

    # 做什么：把训练好的权重加载进模型
    # 为什么：state_dict 里存着训练学到的每一个参数值
    model.load_state_dict(checkpoint["model_state_dict"])

    model = model.to(device)  # 挪到 GPU 上
    model.eval()              # 推理时关掉 dropout

    print(f"Loaded model from step {checkpoint['step']}, "
          f"loss: {checkpoint['loss']:.4f}")
    return model
```

### 文本生成的封装

```python
def generate_text(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 100,
    temperature: float = 0.8,
    top_k: int = 50,
    top_p: float = 0.95,
    device: torch.device = None,
):
    """
    做什么：用训练好的 GPT 模型，根据提示词生成文本。
    为什么：高层接口：分词 → 生成 → 解码。

    参数怎么选：
      temperature：0.2 = 讲事实，0.8 = 均衡，1.5 = 放飞
      top_k：      50 = 标准，10 = 保守，0 = 不启用
      top_p：      0.9 = 推荐，0.5 = 范围窄，1.0 = 不启用
    """
    device = device or next(model.parameters()).device

    # 做什么：把提示词字符串转成 token ID
    input_ids = torch.tensor(
        [tokenizer.encode(prompt)], dtype=torch.long, device=device
    )

    # 做什么：执行自回归生成
    output_ids = model.generate(
        input_ids=input_ids,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
    )

    # 做什么：把生成的 token ID 转回字符串
    return tokenizer.decode(output_ids[0].tolist())
```

### 交互式生成示例

```python
# 加载训练好的模型
model = load_checkpoint("checkpoints/best_model.pt", device)

# 试试不同的生成策略
prompts = [
    "Once upon a time, in a land far away,",
    "The secret to happiness is",
    "If I could travel anywhere in the world, I would go to",
]

for prompt in prompts:
    print(f"\n{'='*60}")
    print(f"Prompt: {prompt}")
    print(f"{'='*60}")

    # 保守：适合事实类
    text = generate_text(
        model, tokenizer, prompt, temperature=0.3, top_k=20,
    )
    print(f"\nConservative (T=0.3, K=20):")
    print(f"  {text[:300]}")

    # 均衡：不错的默认值
    text = generate_text(
        model, tokenizer, prompt, temperature=0.8, top_k=50, top_p=0.9,
    )
    print(f"\nBalanced (T=0.8, K=50, P=0.9):")
    print(f"  {text[:300]}")

    # 有创意：适合写作
    text = generate_text(
        model, tokenizer, prompt, temperature=1.3, top_k=100, top_p=0.95,
    )
    print(f"\nCreative (T=1.3, K=100, P=0.95):")
    print(f"  {text[:300]}")
```

> 📌 **中文版注**：本书的模型是在英文维基百科（WikiText-103）上训练的，所以提示词要用英文。想让它说中文，需要换成中文语料重新训练，并最好换一个对中文友好的分词器（见[第 2 章](02_tokenization.md)的中文版注）。

---

**上一章：**[第 8 章：训练流程](08_training.md)
**下一章：**[第 10 章：完整脚本](10_full_script.md)

---

<sub>本章译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
