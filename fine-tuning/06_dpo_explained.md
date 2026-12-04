# DPO：直接偏好优化

## 简短回答

DPO 教模型更偏向好回答、远离差回答。它不像 RLHF 那样单独训练一个奖励模型，而是直接拿成对的回答来训。每条训练数据给模型看同一个提示下的一个"被选中"回答和一个"被拒绝"回答，模型学着提高被选中回答的概率，降低被拒绝回答的概率。不需要奖励模型，不需要强化学习，只要一份偏好数据集，再对训练损失做一点小改动。

> 📌 **中文版注：**RLHF 是"基于人类反馈的强化学习"，ChatGPT 早期就是靠它从"会说话"变成"会好好说话"的。

## 它在哪个环节

DPO 是一种微调方法。它的起点是一个已经会听指令的对话模型，目标是提升回答质量。先有 RLHF，后有 DPO，DPO 更简单。两者目标一样：让模型的输出更符合人想要的。

```
基座模型（懂语言）
  → 指令微调（会听指令）
    → DPO 或 RLHF（知道哪种回答更好）
      → 对齐后的模型（有用、无害、诚实）
```

## 为什么大多数团队用 DPO 取代了 RLHF

RLHF 有三步：用人类偏好数据训练一个奖励模型；用奖励模型给语言模型的输出打分；用强化学习更新语言模型，让奖励最大化。每一步都复杂又容易出错。奖励模型可能被钻空子，强化学习训练可能不稳定，整个过程需要一直盯着。

DPO 只有一步：用改过的损失函数，直接在偏好数据上训练语言模型。这个损失鼓励模型相对于被拒绝的回答，更提高被选中回答的概率。没有单独的奖励模型，没有强化学习算法，也就没有那些不稳定。训练循环和普通微调一样，只是换了损失函数。

## DPO 怎么运作

DPO 比较同一个提示下的两个回答，一个是人类选中的，一个是被拒绝的。模型两个都看，然后调整权重，让被选中的更可能出现，被拒绝的更不可能出现。

DPO 损失是一种改造过的交叉熵损失。

```
已知：
  prompt: "Explain gravity to a child"
  chosen: "Gravity is the force that pulls things toward each other."
  rejected: "Gravity is a fundamental interaction."

DPO 损失：
  log_ratio = log(P(chosen | prompt)) - log(P(rejected | prompt))
  loss = -log(sigmoid(beta * log_ratio))
```

beta 参数控制把模型往被选中回答那边推得多用力。beta 越大，偏好信号越强；beta 越小越保守。常见取值是 0.1 到 0.5。

参考模型就是 DPO 训练之前的那个模型。DPO 拿当前模型的概率和参考模型的概率做比较，防止模型偏离原来的行为太远。没有参考模型，模型可能学会一字不差地复读被选中的回答；有了参考模型，它学到的是好回答的一般规律。

```
带参考模型的完整 DPO 损失：

log_ratio_current = log(P_current(chosen | prompt)) - log(P_current(rejected | prompt))
log_ratio_ref = log(P_ref(chosen | prompt)) - log(P_ref(rejected | prompt))
loss = -log(sigmoid(beta * (log_ratio_current - log_ratio_ref)))
```

DPO 管用的关键，就是减去参考模型的那个对数比值。它问的是：当前模型对被选中回答的偏好，是否比参考模型更强？如果是，损失就小；如果不是，损失就大，模型会被更新。

## 数据格式

DPO 的训练数据很简单，每条包含一个提示、一个被选中的回答、一个被拒绝的回答。

```json
{
  "prompt": "Explain gravity to a child.",
  "chosen": "Gravity is what keeps your feet on the ground. It pulls everything toward the Earth.",
  "rejected": "Gravity is a fundamental interaction. Newton described it mathematically."
}
```

被选中的回答更好，可能是用词更简单，可能是更完整，也可能是没有事实错误。被拒绝的回答更差，可能是满口术语，可能是太简短，也可能有错。模型从两者的差别里学习。

DPO 训练的效果完全取决于偏好对的质量。如果被拒绝的回答其实比被选中的更好，模型就学反了。每一对偏好都得仔细挑选。高质量数据做起来很贵，但要想效果好就省不了。

## 一个小代码例子

```python
import torch
import torch.nn.functional as F

def dpo_loss(policy_model, reference_model, prompt_ids,
             chosen_ids, rejected_ids, beta=0.1):
    """
    计算单个偏好对的 DPO 损失。
    policy_model 是正在训练的模型。
    reference_model 冻结不动，代表 DPO 之前的行为。
    """
    with torch.no_grad():
        ref_chosen_logp = reference_model(chosen_ids)[0].log_softmax(-1).sum()
        ref_rejected_logp = reference_model(rejected_ids)[0].log_softmax(-1).sum()
    ref_log_ratio = ref_chosen_logp - ref_rejected_logp

    policy_chosen_logp = policy_model(chosen_ids)[0].log_softmax(-1).sum()
    policy_rejected_logp = policy_model(rejected_ids)[0].log_softmax(-1).sum()
    policy_log_ratio = policy_chosen_logp - policy_rejected_logp

    logits = policy_log_ratio - ref_log_ratio
    loss = -F.logsigmoid(beta * logits)

    return loss


# 用法示例（示意）
preference_pairs = [
    {
        "prompt": "Explain gravity to a child.",
        "chosen": "Gravity is what keeps your feet on the ground.",
        "rejected": "Gravity is a fundamental physical interaction.",
    },
    {
        "prompt": "What is the capital of France?",
        "chosen": "The capital of France is Paris. It is known for the Eiffel Tower.",
        "rejected": "Paris.",
    },
]

policy_model = ...  # 你的对话模型
reference_model = ...  # 同一个模型的冻结副本

for pair in preference_pairs:
    prompt_ids = tokenize(pair["prompt"])
    chosen_ids = tokenize(pair["chosen"])
    rejected_ids = tokenize(pair["rejected"])

    loss = dpo_loss(policy_model, reference_model, prompt_ids,
                    chosen_ids, rejected_ids, beta=0.1)
    loss.backward()
    optimizer.step()
```

> 📌 **中文版注：**这段代码只演示损失的结构，有几处和真正的 DPO 不一样，照抄会训歪：
> - `log_softmax(-1).sum()` 把整个词表上所有 token 的对数概率全加起来了。正确做法是把提示和回答拼在一起送进模型，用 `gather` 取出回答里每个**实际 token** 的对数概率，再求和。
> - `prompt_ids` 传进去了却没用上，模型算的不是"给定提示时回答的概率"。
> - 循环里缺了 `optimizer.zero_grad()`，梯度会一直累加。
>
> 实际项目里一般直接用 Hugging Face TRL 库的 `DPOTrainer`。

## DPO 和 RLHF 对比

| 方面 | RLHF | DPO |
|---|---|---|
| 步骤 | 3 步（奖励模型 + PPO + KL 惩罚） | 1 步（直接算损失） |
| 稳定性 | 可能不稳定，需要仔细调参 | 稳定，就是标准的监督学习 |
| 算力 | 更高，要跑奖励模型 | 更低，只要策略模型 |
| 代码复杂度 | 高，PPO 实现起来很麻烦 | 低，只改损失函数 |
| 数据 | 同样的偏好对 | 同样的偏好对 |
| 效果 | 久经考验，ChatGPT 在用 | 在不少基准上不相上下 |

> 📌 **中文版注：**严格来说 DPO 也要跑参考模型来算概率，只是参考模型的输出可以提前算好缓存起来。

在开源社区，DPO 基本已经取代了 RLHF。它实现起来更简单，在大多数基准上效果差不多。RLHF 的主要优势是能从在线反馈中学习：模型实时生成回答，人实时打分。DPO 需要事先收集好的偏好对。对离线数据集来说，两种方法表现差不多。

## 什么时候用 DPO

当你手上有人类偏好数据，想让模型的回答质量超过单靠指令微调能达到的水平时，用 DPO。前提是模型已经会听指令。DPO 没法教基座模型聊天，只能让已经会聊天的模型聊得更好。

想减少有害输出、提高事实准确性、让回答更简洁，或者让模型贴合某种特定风格时，也可以用 DPO。任何能表达成"两个回答里更喜欢哪个"的质量维度，都可以用 DPO 来优化。

## 要记住的

DPO 直接在偏好对上训练模型，不需要单独的奖励模型。它的损失函数鼓励模型偏向被选中的回答、远离被拒绝的回答。参考模型防止模型偏离原来的行为太远。DPO 比 RLHF 简单、稳定，效果相当，是开源社区做偏好优化的标准方法。

---

**上一篇：**[全量微调](05_full_finetune.md)
**下一篇：**[提示词还是微调](07_prompt_vs_finetune.md)

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
