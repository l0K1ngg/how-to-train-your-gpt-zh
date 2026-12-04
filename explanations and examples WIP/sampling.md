# Temperature、Top-K 和 Top-P：控制文本生成

## 它们是什么

Temperature（温度）、top-k 和 top-p 是三个旋钮，用来控制语言模型怎么生成文本。它们改变的是模型挑下一个词的方式。没有它们，模型永远只挑可能性最大的那一个词，输出会又无聊又重复。有了这几个旋钮，你可以让输出更集中，也可以让它更有创意；可以求稳，也可以放开。

把模型想成一个挑食材的厨师。什么都不控制的话，厨师每道菜都只用最常见的食材：每顿都是鸡肉，每份甜点都是香草味。温度让厨师偶尔试试不那么常见的食材；top-k 把食材柜限制在最靠谱的几样里；top-p 让厨师一直拿食材，直到花样够了就停手。

> 📌 **中文版注：** 换成中文场景就是「今天吃什么」：不加控制，永远是食堂排队最长的那个窗口。

## 用在哪里

这几个旋钮作用在模型刚算出原始分数之后、挑下一个 token 之前。

```
Model output (logits for 50257 tokens)
  → Divide by temperature
    → Keep only top-k tokens
      → Keep tokens until cumulative probability exceeds top-p
        → Softmax to probabilities
          → Pick one token randomly
```

（流程：模型输出 50257 个 token 的 logits → 除以温度 → 只保留前 k 个 → 按累计概率保留到超过 p 为止 → softmax 成概率 → 随机抽一个。）

它们只在生成文本时用，训练时不用。训练时模型总能看到正确答案；生成时没有正确答案，模型得在所有可能的下一个词里探索，这几个旋钮控制的就是怎么探索。

## 为什么需要它们

不加任何控制，模型只做一件事：挑概率最高的 token。每次都是。

```
Prompt: "The cat sat on the"
Model prediction always: "mat"
Generated: "The cat sat on the mat. The cat sat on the mat. The cat sat on the mat..."
```

输出开始打转，卡在一个循环里。原因是语言里概率最高的那条路常常就是个环：模型说完 *The cat sat on the mat*，接下来最可能的续写又是 *The cat sat on the mat*。概率本身形成了一个陷阱。

> 📌 **中文版注：** 自己训的小模型用中文贪心解码时也很容易看到这种复读，比如「中国的首都是北京，北京是中国的首都，北京是中国的首都……」。可以拿[中文版新增章节](../chinese/README.md)训出来的模型，把 temperature 调到 0.1 试试。

这几个旋钮通过引入可控的随机性打破陷阱。模型不再总是挑第一名，有时挑第二、第三名。输出依然通顺，但不再重复。

## 温度：模型该多大胆

温度就是一次除法：把模型的每个原始分数都除以温度。

```
Low temperature (0.3):
  Scores are amplified. The top token gets even more probability.
  The model is confident and predictable.

  Prompt: "The capital of France is"
  Output: "Paris, which is located in the Île-de-France region."

High temperature (1.5):
  Scores are flattened. All tokens get more equal probability.
  The model is creative and unpredictable.

  Prompt: "The capital of France is"
  Output: "Paris, where baguettes dream of becoming croissants."
```

低温（0.3）会放大分数差距，第一名的概率更高，模型自信、可预测，答「巴黎，位于法兰西岛大区」；高温（1.5）会把分数拉平，各个 token 的概率更接近，模型有创意、难预测，可能答「巴黎，那里的法棍梦想着变成可颂」。

算起来很简单。下面是只有四个候选 token 的小例子。

```python
logits = [4.0, 2.0, 1.0, 0.5]

# 温度 0.5（集中）
scaled = [4.0/0.5, 2.0/0.5, 1.0/0.5, 0.5/0.5]
       = [8.0, 4.0, 2.0, 1.0]
probs  = softmax([8.0, 4.0, 2.0, 1.0])
       = [0.97, 0.02, 0.01, 0.00]
# token 0 有 97% 的概率，非常自信。

# 温度 2.0（有创意）
scaled = [4.0/2.0, 2.0/2.0, 1.0/2.0, 0.5/2.0]
       = [2.0, 1.0, 0.5, 0.25]
probs  = softmax([2.0, 1.0, 0.5, 0.25])
       = [0.48, 0.18, 0.18, 0.16]
# token 0 只有 48% 的概率，分布散开多了。
```

> 📌 **中文版注：** 原文温度 2.0 那组概率算错了。softmax([2.0, 1.0, 0.5, 0.25]) 实际是 [0.57, 0.21, 0.13, 0.10]，第一名还有 57%。温度 0.5 那组精确值是 [0.979, 0.018, 0.002, 0.001]。结论不变：温度越高，分布越平。

温度为 0 表示永远挑最可能的 token，这叫贪心解码（greedy decoding）。温度为 1 表示按原始概率来，不做修改。高于 1 更随机，低于 1 更集中。

> 📌 **中文版注：** 「温度为 0」只是个说法，真除以 0 会得到 inf/nan。本仓库 `main.py` 里的 `generate()` 就是直接 `logits / temperature`，传 0 会出错；想要贪心解码，传一个很小的值（如 0.01）或者改成直接取 `argmax`。各家 API 允许填 0，是因为它们在内部把 0 特殊处理成了 argmax。

## Top-K：只看最好的几个

温度能把概率摊开，但哪怕再小的概率，也意味着有机会冒出完全胡扯的词。top-k 设了一条硬线：只考虑最可能的 k 个 token，其余的概率都变成 0。

```python
# 调完温度后，全部 50257 个 token 都有一点概率
# top-k=50 时只保留最可能的 50 个

v, _ = torch.topk(logits, 50)
logits[logits < v[:, -1:]] = float('-inf')
# 现在只有 50 个 token 的概率不为 0
```

常用的值是 50。它能去掉真正离谱的续写，又保留足够的多样性。k 小一点（比如 10）输出更集中，大一点（比如 200）更多样。

## Top-P：按自信程度动态截断

top-k 永远保留正好 k 个 token，但模型的自信程度每个词都不一样。有时模型很确定，只有少数几个词说得通；有时模型拿不准，很多词都合理。top-p 会根据情况调整。

top-p 也叫核采样（nucleus sampling），保留累计概率超过 p 的最小 token 集合。

```
Tokens sorted by probability:
[0.45, 0.22, 0.13, 0.08, 0.05, 0.03, 0.02, 0.01, 0.01]

Top-p = 0.9:
  Cumulative: 0.45 > keep
  Cumulative: 0.45 + 0.22 = 0.67 > keep
  Cumulative: 0.45 + 0.22 + 0.13 = 0.80 > keep
  Cumulative: 0.45 + 0.22 + 0.13 + 0.08 = 0.88 > keep
  Cumulative: 0.45 + 0.22 + 0.13 + 0.08 + 0.05 = 0.93 > stop!
  Keep first 5 tokens. Drop the rest.

Top-p = 0.5:
  Cumulative: 0.45 > keep
  Cumulative: 0.45 + 0.22 = 0.67 > stop!
  Keep first 2 tokens.
```

（按概率从高到低累加：p=0.9 时，加到第 5 个 token 累计 0.93，越过了 0.9，保留前 5 个；p=0.5 时，加到第 2 个累计 0.67，保留前 2 个。越线的那个 token 本身也保留。）

模型很自信时，前几个 token 加起来可能就有 0.9 了，top-p 只留这几个；模型拿不准时，要很多 token 才凑够 0.9，top-p 就多留一些。正因为能自适应，top-p 常常比 top-k 更受欢迎。

## 推荐的组合

大多数线上系统三个一起用。

```python
logits = logits / temperature          # 第 1 步：控制随机程度
logits = filter_top_k(logits, k=50)   # 第 2 步：去掉胡扯的词
logits = filter_top_p(logits, p=0.9)  # 第 3 步：按自信程度调整
probs = softmax(logits)                # 第 4 步：转成概率
next_token = sample(probs)            # 第 5 步：抽一个
```

日常对话常用、效果也不错的默认值是 temperature 0.7、top-p 0.9、top-k 50。要事实性回答就调低温度，写创意内容就调高。

> 📌 **中文版注：** 国产模型的官方建议可以对照着看（以各自最新文档为准）：
> - **Qwen2.5 指令版**：仓库里 `generation_config.json` 给的是 temperature 0.7、top_p 0.8、top_k 20，另加 repetition_penalty 1.05 防复读。
> - **DeepSeek API**：官方文档按场景给温度，代码和数学 0.0，数据分析 1.0，通用对话和翻译 1.3，创意写作 1.5。它的温度会在服务端做一次换算，所以数值看起来比别家高，不能直接套到本地模型上。
> - **DeepSeek-R1 这类推理模型**：官方建议温度 0.5~0.7（推荐 0.6），太低容易陷入无限重复。

## 一个小代码示例

```python
import torch
import torch.nn.functional as F

def sample_next_token(logits, temperature=1.0, top_k=None, top_p=None):
    # 应用温度
    logits = logits / temperature

    # top-k 过滤
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, -1:]] = float('-inf')

    # top-p 过滤
    if top_p is not None:
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        cumulative_probs = torch.cumsum(
            F.softmax(sorted_logits, dim=-1), dim=-1)

        sorted_mask = cumulative_probs > top_p
        sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()
        sorted_mask[:, 0] = False

        mask = sorted_mask.scatter(1, sorted_indices, sorted_mask)
        logits[mask] = float('-inf')

    # 采样
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)

# 测试
logits = torch.tensor([[4.0, 2.0, 1.5, 0.8, 0.3, 0.1, 0.05, 0.02]])

print("Same prompt different temperatures:")
for temp in [0.3, 0.7, 1.5]:
    sampled = []
    for _ in range(5):
        t = sample_next_token(logits, temperature=temp, top_k=5)
        sampled.append(t.item())
    print(f"  T={temp}: samples={sampled}")
```

> 📌 **中文版注：** top-p 那段里的 `sorted_mask[:, 1:] = sorted_mask[:, :-1].clone()` 是把掩码整体右移一位，作用就是上面说的「越线的那个 token 也保留」，并保证至少留下第一名。这段代码和 `main.py` 里 `GPT.generate()` 的实现完全一样，[中文版新增章节](../chinese/README.md)的 `train_chinese.py` 生成时用的是 temperature 0.8、top_k 50，没开 top-p，可以自己加上 `top_p=0.9` 对比效果。

## 需要记住的

温度、top-k 和 top-p 控制模型在生成文本时怎么挑下一个 token。温度调整整个分布的随机程度；top-k 只留最好的 k 个；top-p 根据模型的自信程度决定留几个。

不加控制，文本生成是确定的、重复的，模型会一直绕着同几句话打转。加上这些控制，生成就变得多样、自然。同一个模型，温度不同，文风也不同。这就是为什么同一个语言模型既能写技术文档，也能写诗：模型没变，变的是旋钮。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
