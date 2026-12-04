# 束搜索：让生成更准确

## 简单说

束搜索（beam search）每一步都同时保留好几个候选序列，而不是只挑一个 token。每个位置上，它考虑把当前序列往下接的最好的 K 种方式，这个 K 叫束宽（beam width），通常是 3 到 5。生成的文本更准确，但没那么有创意。翻译、摘要这类「答对比有趣更重要」的任务，束搜索是标准做法。

可以想成侧方停车。贪心搜索看到第一个空位就停进去；采样可能停在停车场任何地方；束搜索则同时试好几种倒车入库的路线，最后挑停得最好的那个位置。

## 放在哪个环节

束搜索替换的是生成循环里逐个 token 采样的那一步。它不改模型，也不改训练，只改怎么用模型的预测去拼出输出序列。

```
Generation strategies:
  Greedy:   Pick the single highest probability token. Fast. Repetitive.
  Sampling: Pick randomly from the probability distribution. Creative. Variable.
  Beam:     Maintain K sequences. Check all K×V next tokens. Keep top K.
            Accurate. Deterministic. Slower.
```

（贪心：只挑概率最高的那个 token，快，但会重复。采样：按概率分布随机挑，有创意，结果每次不同。束搜索：保留 K 个序列，检查全部 K × V 个下一个 token 的组合，留下最好的 K 个；准确、确定、更慢。V 是词表大小。）

## 一步一步怎么做

假设让模型用束宽 3 续写 *The cat sat on the*（猫坐在……上）。

### 第 1 步：开始

只有一个序列，束里唯一的一项就是提示词。我们要再生成 4 个 token。

```
Beam (size 1): ["The cat sat on the"]
```

### 第 2 步：第一个 token

模型处理提示词，给出下一个 token 的 logits。我们不只挑一个，而是看前 3 名。

```
Top tokens and their probabilities:
  "mat"   : logit = 4.2, prob = 0.45
  "floor" : logit = 3.1, prob = 0.22
  "table" : logit = 2.5, prob = 0.12
  "chair" : logit = 1.8, prob = 0.08
  "rug"   : logit = 1.2, prob = 0.05
  ... (50257 total)
```

（mat 垫子 0.45，floor 地板 0.22，table 桌子 0.12，chair 椅子 0.08，rug 地毯 0.05……共 50257 个。）

用前 3 名扩展束：

```
Beam (size 3):
  Sequence A: "The cat sat on the mat"     (score = 0.45)
  Sequence B: "The cat sat on the floor"   (score = 0.22)
  Sequence C: "The cat sat on the table"   (score = 0.12)
```

### 第 3 步：第二个 token

现在 3 个序列各自让模型预测下一个 token，每个序列都得到 50257 个概率。把每个候选的概率和它所在序列的累计分数结合起来：

```
For Sequence A ("... mat"):
  "and"    : prob = 0.35  → cumulative = 0.45 × 0.35 = 0.158
  ","      : prob = 0.25  → cumulative = 0.45 × 0.25 = 0.113
  "because": prob = 0.18  → cumulative = 0.45 × 0.18 = 0.081
  ...

For Sequence B ("... floor"):
  "and"    : prob = 0.30  → cumulative = 0.22 × 0.30 = 0.066
  ","      : prob = 0.20  → cumulative = 0.22 × 0.20 = 0.044
  ...

For Sequence C ("... table"):
  "and"    : prob = 0.28  → cumulative = 0.12 × 0.28 = 0.034
  ...
```

一共 3 × 50257 个候选，按累计分数挑前 3 名：

```
Beam (size 3):
  "The cat sat on the mat and"      (score = 0.158)
  "The cat sat on the mat,"         (score = 0.113)
  "The cat sat on the mat because"  (score = 0.081)
```

注意，前三名全都以 *mat* 开头，束收敛到了同一个前缀上。这在束搜索里很常见：排在前面的候选往往共享前缀。束搜索不是三个独立的搜索，而是一个搜索同时维护着三种候选续写。

### 第 4 步及以后

一直继续，直到达到最大长度，或者所有序列都以文本结束 token 收尾。最后挑累计分数最高的那个序列。

```
Final beam (after 4 tokens):
  "The cat sat on the mat and then"          (score = 0.098)
  "The cat sat on the mat and waited"        (score = 0.072)
  "The cat sat on the mat and the"           (score = 0.054)

Top result:
  "The cat sat on the mat and then"
```

## 为什么用对数概率

注意分数每一步都在相乘：0.45 × 0.35 = 0.158。到第 10 步，累计分数可能只剩 0.000001。这么小的数不好比较，因为浮点精度有限。

办法是用对数概率：不相乘，改成相加，所有数都能保持在好处理的范围内。

```
Cumulative score = prob_1 × prob_2 × prob_3 × ...
Cumulative log score = log(prob_1) + log(prob_2) + log(prob_3) + ...

For mat → and:
  log score = log(0.45) + log(0.35) = -0.798 + (-1.050) = -1.848
  Score = e^(-1.848) = 0.158  (same as before)
```

（mat → and：对数分数 = log(0.45) + log(0.35) = −1.848，取指数还是 0.158，和前面一样。）

对数概率永远是负数，所以累计分数每一步都更负。这意味着短序列仅仅因为加的负数少，分数就更高。不做归一化的话，束搜索天然偏爱短输出。

解决办法是长度归一化：用累计对数分数除以生成的 token 数（的某个次方）。

```
Normalized score = cumulative_log_score / length^α

α = 0: no normalization (favors short sequences)
α = 1: full normalization (favors long sequences)
α = 0.6 to 0.8: standard (balanced)
```

（α = 0：不归一化，偏爱短序列；α = 1：完全归一化，按平均每个 token 的分数比较，相对偏向长序列；α = 0.6 到 0.8：常用的折中。）

不归一化，模型可能生成一个 token 就打句号，因为任何续写都会让分数变差。归一化之后，模型才会被鼓励给出完整的回答。

## 束搜索、贪心和采样对比

```
Prompt: "The cat sat on the"

Greedy (beam=1):
  "The cat sat on the mat and then the cat sat on the mat and then..."

Sampling (T=0.8, top_k=50):
  "The cat sat on the windowsill watching birds flutter past the garden."

Beam search (beam=5):
  "The cat sat on the mat and waited patiently for its owner to come home."
```

（贪心：「猫坐在垫子上然后猫坐在垫子上然后……」；采样：「猫坐在窗台上，看着鸟儿掠过花园。」；束搜索：「猫坐在垫子上，耐心地等主人回家。」）

贪心会重复，因为它永远挑最可能的那一个 token，而 *the cat sat on the mat* 后面最可能的续写，又是一句 *the cat sat on the mat*，概率陷阱逃不出去。

采样有时会挑不那么可能的 token，从而逃出陷阱。结果更有趣，但有时不通，每次生成的质量都不一样。

束搜索探索多条路径，挑出最好的完整序列。它能避开重复陷阱，因为 *and waited patiently* 的累计概率可能比绕回 *the* 更高。结果准确、连贯，但没那么有创意。

> 📌 **中文版注：** 这三条输出都是示意，不是真实运行结果。而且「束搜索能避开重复」只在翻译、摘要这类输出受输入约束的任务里大致成立。在开放式续写里，束搜索反而以容易重复、内容平淡出名：Holtzman 等人 2019 年的论文《The Curious Case of Neural Text Degeneration》专门研究过这个现象，并因此提出了 top-p（核采样）。这也是为什么今天的聊天大模型基本都用采样，而不用束搜索。下文「重复问题」一节也承认了这一点。

## 简化版束搜索实现

```python
import torch
import torch.nn.functional as F

def beam_search_generate(model, input_ids, max_new_tokens, beam_width=5,
                         length_penalty=0.7, temperature=1.0):
    """
    用束搜索生成文本。
    返回最好的那一个序列。
    """
    model.eval()
    device = input_ids.device

    # 每个束是一个序列，我们同时维护 beam_width 个序列
    beams = [(input_ids.clone(), 0.0)]  # （序列, 累计对数分数）
    finished_beams = []

    for step in range(max_new_tokens):
        candidates = []

        for seq, score in beams:
            if seq[0, -1].item() == eos_token_id:
                finished_beams.append((seq, score / (len(seq[0]) ** length_penalty)))
                continue

            with torch.no_grad():
                logits, _ = model(seq[:, -max_seq_len:])
                logits = logits[:, -1, :] / temperature
                top_k_logits, top_k_indices = torch.topk(
                    logits, beam_width * 2, dim=-1
                )
                log_probs = F.log_softmax(top_k_logits, dim=-1)

            for j in range(beam_width * 2):
                token = top_k_indices[0, j:j+1]
                new_seq = torch.cat([seq, token.unsqueeze(0)], dim=1)
                new_score = score + log_probs[0, j].item()
                candidates.append((new_seq, new_score))

        # 按分数保留前 beam_width 个候选
        candidates.sort(key=lambda x: x[1], reverse=True)
        beams = candidates[:beam_width]

        if len(finished_beams) >= beam_width:
            break

    # 把剩下的束也算作已完成
    for seq, score in beams:
        finished_beams.append(
            (seq, score / (len(seq[0]) ** length_penalty))
        )

    # 挑出最好的已完成序列
    finished_beams.sort(key=lambda x: x[1], reverse=True)
    return finished_beams[0][0]


# 用法
prompt_ids = tokenizer.encode("The cat sat on the", return_tensors="pt")
output_ids = beam_search_generate(model, prompt_ids, max_new_tokens=30, beam_width=5)
text = tokenizer.decode(output_ids[0])
```

关键在第 33 行：每个序列考虑 `beam_width × 2` 个候选，而不只是 `beam_width` 个。因为有些候选共享前缀，下一步会合并；每个来源序列多考虑一倍的候选，束就有更多样的选择。

> 📌 **中文版注：** 这段代码直接跑不起来，而且有一个会让结果出错的 bug：
> 1. **概率算错了。** `log_softmax` 是对**只取了前 2K 个**的 logits 做的，等于把这 2K 个 token 的概率重新归一化成和为 1，不同序列之间的分数就没法比较了。正确做法是先对整个词表做 `F.log_softmax(logits, dim=-1)`，再用 `torch.topk` 取前 2K 个。
> 2. **变量没定义。** `eos_token_id`、`max_seq_len` 要自己传进来（本仓库里分别是 `tokenizer.eos_token_id` 和 `model.config.max_seq_len`）。
> 3. **分词器接口不对。** `tokenizer.encode(..., return_tensors="pt")` 是 Hugging Face 的写法，本仓库的分词器要写成 `torch.tensor([tokenizer.encode("...")])`。
> 4. **取 2K 个的原因说得不对。** Hugging Face 等实现多取一倍，主要是防止前 K 个里有的候选以结束符收尾、被移进已完成列表后，束里凑不够 K 个继续搜索的序列，而不是因为「前缀会合并」。

## 各种策略什么时候用

```
Greedy (beam=1):     Translation. Code generation. Tasks where the
                     output should be the single most likely answer.
                     Fast but can get stuck in loops.

Beam search (3-5):   Summarization. Captioning. Speech recognition.
                     Tasks where accuracy matters over creativity.
                     Good for structured output with clear right answers.

Sampling (T=0.8):    Creative writing. Dialogue. Story generation.
                     Tasks where diversity and interest matter.
                     Different each time. Less repetitive than greedy.

Beam + sampling:     Some production systems combine beam search with
                     small sampling to add slight variety while
                     maintaining quality. Rarely needed.
```

| 策略 | 适用 | 特点 |
|---|---|---|
| 贪心（束宽 1） | 翻译、写代码，输出应该是唯一最可能答案的任务 | 快，但可能陷入循环 |
| 束搜索（3~5） | 摘要、图片描述、语音识别，准确比创意重要的任务 | 适合有明确正确答案的结构化输出 |
| 采样（T=0.8） | 创意写作、对话、写故事，多样性和趣味重要的任务 | 每次不同，比贪心少重复 |
| 束搜索 + 采样 | 有些线上系统在束搜索里加一点采样，在保质量的同时加点变化 | 很少需要 |

> 📌 **中文版注：** 这张表把「翻译」放进了贪心，和开头说的「翻译用束搜索是标准做法」矛盾。传统的神经机器翻译（比如 2017 年 Transformer 论文里的翻译实验，用的是束宽 4）普遍用束搜索；现在用大模型做翻译时，则多用低温度采样或贪心。

束搜索大约比贪心慢「束宽」倍：束宽 5，每一步就要做 5 次前向传播，而不是 1 次。用上 KV 缓存可以减少这部分开销，因为各个束共享同一个前缀，共享前缀的键和值可以缓存起来。

## 重复问题

束搜索仍然可能产生重复的输出：束收敛到同一个前缀上，然后开始打转。重复比贪心解码更隐蔽，但依然存在。

解决办法有 n-gram 屏蔽（不允许同一个 n-gram 在一个束里出现两次）和重复惩罚（降低已经出现过的 token 的概率）。这些在束搜索之上叠加使用，是线上系统的标准配置。

> 📌 **中文版注：** Hugging Face 的 `model.generate()` 里，这几样都是现成参数：`num_beams=5` 开束搜索，`no_repeat_ngram_size=3` 屏蔽重复的三元组，`repetition_penalty=1.1` 做重复惩罚，`length_penalty` 就是上文的 α。对中文要小心 n-gram 屏蔽：中文 token 往往是单字或双字，「的」「是」这种字本来就会反复出现，屏蔽太狠会让句子变得别扭。

## 需要记住的

束搜索同时维护多个候选序列，最后挑出最好的一个。它比贪心解码准确，比采样稳定；用对数概率避免浮点下溢，用长度归一化避免偏爱短序列。

大多数任务的标准束宽是 5。束宽更大会更慢，收益递减；更小则越来越接近贪心。

束搜索最适合有明确正确答案的任务，比如翻译和摘要；不适合创意写作，那里多样性比准确更重要。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
