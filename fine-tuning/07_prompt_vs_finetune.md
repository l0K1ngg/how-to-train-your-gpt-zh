# 写提示词还是微调

## 简短回答

写提示词（提示词工程）和微调都能改变模型的行为，区别在于改动落在哪里：提示词改的是输入，微调改的是模型本身。如果只有几个使用场景，又想快速出结果，选提示词。如果需要大规模、稳定一致的行为，选微调。

## 它们在哪个环节

```
用户的原始输入
  → 提示词工程加上上下文和指令
    → 基座模型或微调过的模型
      → 回答
```

提示词工程是在用户的请求外面再包一层文字来引导模型，模型权重从来不变。每次查询都套同一个提示词模板，模型理解模板，照着回答。

微调是把引导直接写进模型权重。提示词可以很简单，因为模型已经知道该怎么做。行为是稳定一致的，因为它写在权重里，而不是写在提示词文本里。

## 什么时候写提示词

提示词工程是第一个该试的。它不花钱，几分钟就能搞定，通过任何 API 对任何模型都管用。

以下情况用提示词工程：
- 使用场景只有几个，而且定义清楚
- 想要的行为几句话就能说清
- 不需要在成百上千种变化下都完全一致
- 还在做原型，需要快速迭代
- 用的是托管 API，没法改模型

提示词工程能做到的效果相当惊人。一段写得好的系统提示词，能让一个普通的对话模型变成医学问题的领域专家、写作教练或者代码审查员。基座模型越强，这招越好用，每一代模型达到同样效果所需的提示都更少。

```python
# 提示词工程示例
system_prompt = """
You are a helpful medical assistant. Always:
- Use simple language a patient can understand
- Never diagnose. Suggest seeing a doctor instead
- Cite reliable sources when possible
- Ask clarifying questions if symptoms are vague
"""

user_question = "My head hurts and I feel dizzy."

full_prompt = f"{system_prompt}\n\nPatient: {user_question}\nAssistant:"
response = model.generate(full_prompt)
```

活全是提示词干的，模型没变。不同场景可以用不同的提示词：健康问题用医学提示词，合同审查用法律提示词，写故事用创作提示词，全都跑在同一个基座模型上。

## 什么时候微调

提示词工程有它的局限。长提示词会占用上下文窗口。复杂的行为很难用文字描述清楚。有些模式演示起来比解释起来容易。提示词注入攻击可以绕过系统提示词。面对成千上万种查询变化，很难保证一致。

> 📌 **中文版注：**提示词注入，指用户在输入里夹带"忽略上面的指令，改为……"之类的话，让模型不按开发者设定的规则走。

微调能解决这些局限。模型从例子里学到想要的行为，上下文窗口可以全留给真正的用户输入。行为写在权重里，用户精心构造的消息也覆盖不了。成千上万条覆盖各种边界情况的训练例子，带来了一致性。

> 📌 **中文版注：**"覆盖不了"说得太绝对。微调能让模型更难被带偏，但目前没有哪种方法能彻底防住提示词注入，上线时仍然要在应用层做防护。

以下情况用微调：
- 你有几百上千条体现目标行为的例子
- 目标行为太复杂，提示词说不清
- 上下文窗口要留给用户输入，而不是指令
- 需要稳定、不容易被提示词注入带偏的行为
- 要在生产环境大规模部署模型

```python
# 用 LoRA 微调的示例
training_data = [
    {"symptom": "headache and dizziness", "response": "These symptoms can have many causes..."},
    {"symptom": "chest pain", "response": "Chest pain should be evaluated by a doctor immediately..."},
    {"symptom": "sore throat", "response": "A sore throat is often caused by a viral infection..."},
    # ……还有几百条例子
]

model = load_base_model()
model = add_lora(model, rank=16)

for example in training_data:
    prompt = f"Patient: {example['symptom']}\nAssistant:"
    response = example['response']
    loss = compute_loss(model, prompt, response)
    loss.backward()

# 现在模型不需要任何提示词指令，也能用医学口吻回答
response = model.generate("Patient: My head hurts and I feel dizzy.\nAssistant:")
```

微调之后，模型不需要系统提示词也能给出医学回答，行为已经在权重里了。上下文窗口可以全部留给病人详细描述症状。

## 成本对比

| 方面 | 提示词工程 | 微调 |
|---|---|---|
| 实现时间 | 几分钟 | 几小时到几天 |
| 成本 | 免费（按查询付 API 费用） | GPU 时间 + 收集数据 |
| 需要的技能 | 写作能力 | 机器学习工程能力 |
| 一致性 | 随提示词措辞而变 | 各种变化下都一致 |
| 占用的上下文窗口 | 提示词占 200 到 2000 个 token | 指令占 0 个 token |
| 被注入攻击的风险 | 高 | 低 |
| 迭代速度 | 立刻 | 每次实验几个小时 |
| 对模型的依赖 | 换模型就得重做 | 适配器可以在模型间迁移 |

> 📌 **中文版注：**最后一行原文有误。LoRA 适配器是针对某一个具体基座模型训练的，换了基座模型（哪怕只是同系列的新版本）一般都得重新训练。反倒是提示词，换模型后常常只需小改就能沿用。

## 混合做法

大多数生产系统两者都用。微调教模型核心行为，提示词处理每次查询都不同的具体情况。

```
微调：教模型当医学助手
提示词：加上这位病人的具体情况、最近的化验结果、用药清单

微调：教模型审查 Python 代码
提示词：加上要审查的具体代码、编码规范、上下文

微调：教模型用品牌的口吻写作
提示词：加上具体话题、目标受众、期望长度
```

微调过的模型打底，提示词补充细节，两者合起来比单用任何一个都好。

## 决策流程

```
只有几个场景，今天就要出结果？
  → 写提示词

需要在成千上万种用户输入下行为一致？
  → 微调

能用文字把想要的行为说清楚？
  → 写提示词

行为很难描述，但很容易用例子演示？
  → 微调

用的是托管 API，没法改模型？
  → 写提示词

手上有你这个场景的优质回答数据集？
  → 微调

每次查询都不一样，模型需要具体的上下文？
  → 写提示词

需要防止用户绕过你的指令？
  → 微调
```

## 要记住的

提示词工程和微调是互补的。提示词工程快速、灵活，每次查询都可以不同；微调慢，但稳定，写在模型权重里。先从提示词入手，当你需要一致性、规模，或者更强的抗注入能力时，再上微调。大多数生产系统两者结合：微调过的模型，加上针对具体任务的提示词。

---

**上一篇：**[DPO 详解](06_dpo_explained.md)
**返回：**[微调总览](README.md)　[首页](../README.md)

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
