# 投机解码：让生成快 3 倍

## 简单说

投机解码（speculative decoding）用两个模型一起生成文本，比任何一个单独跑都快。一个小而快的模型叫草稿模型（draft model），先快速生成几个候选 token；一个大而慢的模型叫目标模型（target model），一次前向传播把它们全部检查一遍。通过的 token 留下，没通过的由大模型重新生成。最终的文本和大模型单独生成的完全一样，但速度快两到三倍。

可以想成资深工程师和初级工程师合作：初级工程师很快写出初稿，资深工程师审一遍，对的部分直接通过，错的部分自己重写。最终文档是资深工程师的水平，但因为资深工程师只需要改、不用从头写，所以快得多。

> 📌 **中文版注：** 换成更日常的比方：输入法联想。你打一个字，输入法猜出后面几个字，猜对了你直接按空格，猜错了再自己打。你（大模型）决定最终写什么，输入法（小模型）只是帮你省按键。

## 放在哪个环节

投机解码只用在推理阶段。它不改训练，不改模型权重，只改生成循环，可以用在任何自回归模型上，不需要重新训练。

```
Without speculative decoding:
  Large model generates one token at a time
  Each token requires one full forward pass
  100 tokens = 100 forward passes of the large model

With speculative decoding:
  Small model drafts K tokens per step
  Large model verifies K tokens in one forward pass
  Accepts some. Rejects and regenerates others.
  100 tokens ≈ 100/K forward passes of the large model
                + 100 forward passes of the small model
  If K=4 and small model is 10× faster: ~2-3× total speedup
```

（没有投机解码：大模型一次生成一个 token，100 个 token 就是 100 次大模型前向传播。有投机解码：小模型每步起草 K 个 token，大模型一次前向传播验证这 K 个，接受一部分、拒绝并重新生成其余的。100 个 token 大约是 100/K 次大模型前向加 100 次小模型前向。K = 4、小模型快 10 倍时，总体约快 2 到 3 倍。）

提速来自把大模型的前向传播换成小模型的前向传播。小模型快得多，哪怕只替换掉一部分大模型的传播，总时间也会下降。

> 📌 **中文版注：** 为什么大模型「一次检查 K 个」和「一次生成 1 个」花的时间差不多？因为生成单个 token 时，GPU 的瓶颈是把几十 GB 的权重从显存搬到计算单元，算力大部分闲着。一次多算几个位置，权重只需要搬一次，几乎是白送的。

## 一步一步怎么做

### 第 1 步：起草

目标模型已经生成到了第 t 个位置，我们要下一个 token。这次不跑大模型，而是让小模型连续跑 K 次，产出 K 个候选 token。

```
Current tokens: "The cat sat on"

Draft model generates:
  Step 1: "the"     (from "The cat sat on")
  Step 2: "mat"     (from "The cat sat on the")
  Step 3: "and"     (from "The cat sat on the mat")
  Step 4: "then"    (from "The cat sat on the mat and")

Draft proposal: ["the", "mat", "and", "then"]
```

（当前文本「The cat sat on」，草稿模型依次生成 the、mat、and、then。）

草稿模型很快。一个只有大模型 10% 大小的模型，生成 4 个 token 大约只花大模型一次前向传播 40% 的时间。所以起草 4 个 token 的成本还不到大模型生成半个 token。

### 第 2 步：验证

大模型拿原序列加上草稿 token，跑一次前向传播。

```
Input to large model: "The cat sat on the mat and then"

The model processes all four new tokens in a single forward pass.
For each position it computes the probability of the draft token
that was at that position.

Output: probability(correct for position t+1)
        probability(correct for position t+2)
        probability(correct for position t+3)
        probability(correct for position t+4)
```

（大模型一次前向传播处理全部 4 个新 token，对每个位置算出「草稿在这里给出的那个 token」的概率。）

一次前向传播检查了 4 个 token。如果全都对，就省下了 3 次大模型前向传播。

### 第 3 步：接受或拒绝

对每个位置，大模型都会算出草稿 token 的概率，以及自己的首选预测。接受规则比较两个模型给出的概率。

```
For position t+1 (where draft proposed "the"):
  Draft model probability: 0.85
  Target model probability: 0.82

  Since target probability is close to draft probability the token
  is accepted. This means the two models agree. "the" stays.

For position t+2 (where draft proposed "mat"):
  Draft model probability: 0.72
  Target model probability: 0.35

  The target model disagrees strongly. The probability ratio is
  too low. The token is rejected. All tokens after this position
  are also rejected.

Result: "the" is accepted. "mat" "and" "then" are rejected.
The target model generates ONE new token at position t+2.
```

（t+1 位置草稿给了 the：草稿模型概率 0.85，目标模型 0.82，两者接近，接受。t+2 位置草稿给了 mat：草稿模型 0.72，目标模型只有 0.35，分歧很大，拒绝，后面的 token 也一起作废。结果：接受 the，拒绝 mat、and、then，由目标模型在 t+2 位置生成一个新 token。）

接受规则基于概率之比：目标模型给草稿 token 的概率和草稿模型自己给的差不多或更高，就接受；低很多，就拒绝。

这能保证输出的分布和大模型单独生成的完全相同。小模型的错误会被发现并纠正，最终文本是大模型的水平。

> 📌 **中文版注：** 上面的例子把接受说成了「接近就接受、差很多就拒绝」，实际是**按概率随机决定**的（见下文「接受的数学」）：t+1 位置是以 0.82 ÷ 0.85 ≈ 96% 的概率接受，t+2 位置是以 0.35 ÷ 0.72 ≈ 49% 的概率接受，并不是一定被拒。

### 第 4 步：继续

接受和拒绝之后，序列往后延长了若干个 token：接受的留下，被拒绝的位置由大模型补上。然后从新的结尾重复这个过程。

```
Sequence after one cycle: "The cat sat on the shelf"

Draft again: "and" "stared" "out" "the"
Verify. Accept "and". Reject "stared" and onward.
Regenerate: "looked"

Sequence: "The cat sat on the shelf and looked"

Continue until enough tokens are generated.
```

（一轮之后是「The cat sat on the shelf」。再起草 and、stared、out、the；验证后接受 and，拒绝 stared 及之后；大模型补上 looked，得到「The cat sat on the shelf and looked」。一直继续，直到生成够了。）

## 接受的数学

投机解码的神奇之处在于，输出在数学上和目标模型单独生成的完全一样。不是近似，是精确相等。

对位置 p 上的每个草稿 token x，接受测试是：

```
1. Compute target model probability:  P_target(x | context)
2. Compute draft model probability:   P_draft(x | context)
3. Accept if: P_target(x) ≥ P_draft(x)
   If P_target(x) < P_draft(x): accept with probability
   P_target(x) / P_draft(x)
```

（1. 算目标模型给 x 的概率；2. 算草稿模型给 x 的概率；3. 如果目标概率 ≥ 草稿概率，直接接受；否则以「目标概率 ÷ 草稿概率」的概率接受。）

目标模型认为这个 token 比草稿模型认为的更可能，就一定接受；认为更不可能，就按比例接受。这个采样过程保证了输出严格服从目标模型的分布。

证明只要几行概率论。但用这个技术不需要懂证明，关键结论是：投机解码给你的就是大模型的质量。不是近似，不是蒸馏，是精确相等。

> 📌 **中文版注：** 原文漏了让「精确相等」成立的关键一步：**拒绝之后补的那个 token，不能直接从目标模型的分布里采，而要从「修正分布」里采**，也就是 max(0, P_target − P_draft) 再归一化。直观理解：草稿模型已经「多给」了某些 token 概率，被拒绝时要从目标模型「多出来」的那部分里补，两步加起来才正好是目标分布。漏了这一步，输出就会偏向草稿模型。另外，如果 K 个草稿全部被接受，目标模型那次前向传播在最后一个位置的预测还能免费再采一个 token，所以每轮最多能前进 K + 1 个 token。这个方法由 Google 的 Leviathan 等人（2022）和 DeepMind 的 Chen 等人（2023）分别独立提出。

## 什么样的草稿模型好

草稿模型要比目标模型小得多，但必须用**同一个分词器**。它应该在相似的数据上训练过，这样它的预测才和目标模型相关。

好的草稿模型：
- 同一架构的小版本（比如用 7B 给 70B 起草）
- 目标模型的蒸馏版
- 同一个模型减少层数或维度
- 一个完全不同、但分词器相同的快速模型

草稿模型自己写文章不需要写得多好，只需要猜对足够多的 token，让接受率说得过去就行。即使只有 60% 的接受率，提速也很可观：5 个草稿 token 接受 3 个，就是用 5 次小模型传播换来了省下 3 次大模型传播。

```
Acceptance rate 50% with K=5 draft tokens:
Old: 100 large model passes
New: 100/2.5 = 40 large model passes + 100 small model passes
Speedup: ~2.0x (if small model is 10% of large model cost)

Acceptance rate 80% with K=5 draft tokens:
Old: 100 large model passes
New: 100/4 = 25 large model passes + 100 small model passes
Speedup: ~3.5x
```

（接受率 50%、K = 5：原来 100 次大模型传播，现在 40 次大模型加 100 次小模型，小模型成本是大模型 10% 时约快 2 倍。接受率 80%：25 次大模型加 100 次小模型，约快 3.5 倍。）

> 📌 **中文版注：** 国产模型里一个用法是 Qwen2.5 家族：0.5B 和 72B 用的是同一个分词器，可以直接拿 0.5B 给 7B、72B 起草，vLLM、Hugging Face `generate(assistant_model=...)` 都支持这种用法。还有不用单独草稿模型的路线：Medusa 在大模型上加几个额外的预测头；北京大学等机构提出的 EAGLE 在特征层面起草；DeepSeek-V3 训练时加了「多 token 预测」（MTP）模块，技术报告里说用它做投机解码，第二个 token 的接受率在 85%~90%。

## 简化版实现

```python
def speculative_generate(target_model, draft_model, tokenizer,
                         prompt, max_new_tokens=100, K=5):
    """
    用投机解码生成文本。
    输出和 target_model.generate() 一样，但更快。
    """
    input_ids = tokenizer.encode(prompt)

    while len(input_ids) < max_new_tokens:
        # 阶段 1：用小模型起草 K 个 token
        draft_ids = input_ids.copy()
        draft_probs = []
        for _ in range(K):
            logits, _ = draft_model(draft_ids[-max_seq_len:])
            probs = F.softmax(logits[:, -1, :], dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).item()
            draft_probs.append(probs[0, next_token].item())
            draft_ids.append(next_token)

        # 阶段 2：用大模型一次性验证
        full_sequence = draft_ids[-max_seq_len:]
        target_logits, _ = target_model(full_sequence)
        target_probs = F.softmax(target_logits, dim=-1)

        # 阶段 3：接受或拒绝
        accepted = 0
        for i in range(K):
            pos = len(input_ids) - K + i
            draft_token = draft_ids[pos]
            target_prob = target_probs[0, pos, draft_token].item()
            draft_prob = draft_probs[i]

            if target_prob >= draft_prob:
                accepted += 1
            elif random.random() < target_prob / draft_prob:
                accepted += 1
            else:
                break

        # 保留被接受的 token
        input_ids = draft_ids[:len(input_ids) - K + accepted]

        # 一个都没接受时，从目标模型采样一个
        if accepted == 0:
            target_probs = F.softmax(target_logits[:, -1, :], dim=-1)
            next_token = torch.multinomial(target_probs, num_samples=1).item()
            input_ids.append(next_token)

    return tokenizer.decode(input_ids)
```

关键细节：目标模型在一次前向传播里处理了全部 K 个草稿 token（第 26 行），提速就来自这里。一次目标模型前向传播检查 K 个草稿 token，大部分被接受的话，就省下了 K − 1 次目标模型传播。

> 📌 **中文版注：** 这段代码只能看思路，几处下标是错的，跑起来结果不对，甚至会死循环：
> 1. **位置算错了。** 草稿 token 在 `draft_ids` 里的位置是 `len(input_ids) + i`，代码写成了 `len(input_ids) - K + i`，检查的其实是提示词里的旧 token；保留时也应该是 `draft_ids[:len(input_ids) + accepted]`，原写法每轮都在往回删。
> 2. **差了一位。** 位置 j 的 logits 预测的是第 j + 1 个 token，所以检查草稿 token `draft_ids[n]` 时，要用 `target_probs[0, n - 1, ...]`。
> 3. **拒绝后的补位不对。** 应该从修正分布 max(0, P_target − P_draft) 里采，而且不只是「一个都没接受」时才补，**每次**在第一个被拒绝的位置都要补一个；全部接受时还能多采一个。
> 4. **其他：** `input_ids` 是 Python 列表，送进模型前要转成张量；`max_new_tokens` 被拿来和包括提示词在内的总长度比较；`max_seq_len`、`random` 没定义或没导入。
>
> 想看能跑的版本，可以读 Hugging Face transformers 里 `assisted_decoding` 的实现，或者 Leviathan 等人论文附录里的伪代码。

## 实际有多大用

一个 700 亿参数的模型，在 A100 上每秒大约生成 10 个 token；一个 70 亿参数的草稿模型，每秒大约 100 个。K = 4、接受率 70% 时，投机解码系统每秒大约能生成 25 个 token，快 2.5 倍，质量零损失。

对用户期待一秒内给出回复的聊天应用来说，这是能用和让人抓狂的区别；对每天生成几百万 token 的批处理流水线来说，这是用一块 GPU 和用三块的区别。

> 📌 **中文版注：** 有个反直觉的地方：批处理、高并发的场景里，GPU 本来就忙着同时算很多请求，投机解码的收益会小很多，甚至变慢。它最适合「单个用户、要低延迟」的场景，比如本地部署的聊天助手。

## 和 KV 缓存的配合

投机解码可以和 KV 缓存一起用。目标模型的缓存在各次验证之间共享，草稿模型也维护自己的缓存。接受之后，目标模型的缓存要加上被接受的 token；拒绝之后，目标模型的缓存要回滚到被拒 token 之前。

缓存管理是实现里最棘手的部分。缓存处理错了，生成就会出问题：模型关注了不该看到的 token，或者没关注到该看的。大多数线上的投机解码实现，花在缓存管理上的代码比接受逻辑还多。

## 需要记住的

投机解码用一个小而快的草稿模型提议 token，用一个大而慢的目标模型验证。接受的留下，拒绝的重新生成，输出在数学上和目标模型单独生成的完全相同。提速来自把昂贵的目标模型传播换成廉价的草稿模型传播。

接受率取决于草稿模型能多好地猜中目标模型会生成什么。大小只有目标模型 10% 的草稿模型，接受率能到 70% 到 80%，每步 4 个候选 token 时，能快 2 到 3 倍。

投机解码是纯粹的推理优化：不用重新训练，不改权重，没有质量损失。对任何模型服务系统来说，这都是白捡的速度。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
