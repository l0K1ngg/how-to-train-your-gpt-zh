# 微调的数据准备

## 简短回答

微调数据就是一堆例子，每个例子告诉模型该怎么做：给一个输入，配上期望的输出。模型看过几千个例子后，会学会其中的规律，对新输入也能给出正确输出。数据的质量比数量重要。清洗数据、统一格式，占了大部分工作量。

## 基本格式

每个例子至少有一条指令和一个回答，有的还带系统提示词或上下文。

```json
{
  "instruction": "Summarize this paragraph in one sentence.",
  "input": "The cat sat on the mat for three hours...",
  "response": "A cat stayed on a mat for an extended period."
}
```

input 字段是可选的，很多任务只需要指令。模型学的是"指令后面跟着回答"这个规律。

## 对话模板

大多数微调过的模型都用对话格式。指令和回答被包在特殊 token 里，告诉模型用户的话在哪结束，助手的回答从哪开始。

```
<|user|>
What is the capital of France?
<|assistant|>
The capital of France is Paris.
<|endoftext|>
```

具体用哪些 token 取决于基座模型。LLaMA 用 `[INST]` 和 `[/INST]`，Mistral 用 `<s>[INST]` 和 `[/INST]`，开源对话模型常用 `<|user|>` 和 `<|assistant|>` 这样的标记。token 用错了，模型认不出格式，输出就是一堆乱码。

> 📌 **中文版注：**上面说的是 Llama 2 的格式，Llama 3 已经换成了 `<|start_header_id|>user<|end_header_id|>` 这一套；国内常用的 Qwen 系列用的是 `<|im_start|>user ... <|im_end|>`。实际操作时不建议手写模板，直接调用 Hugging Face 分词器的 `tokenizer.apply_chat_template(messages)`，它会按模型自带的模板拼好，不容易出错。

## 需要多少数据

最少大约一百条。再少，模型就没法举一反三，只会死记例子，遇到新输入就不行。一千条对大多数任务已经够扎实了。像多轮对话、代码生成这类复杂任务，一万条比较好。超过一万条，收益下降得很快。

```
100 条：    最低限度，模型可能学不会举一反三。
1,000 条：  大多数分类和简单问答任务够用。
5,000 条：  适合指令遵循和摘要。
10,000+ 条：复杂任务。再往上收益递减。
```

每条例子的质量比总数更重要。一千条精心写的例子胜过一万条粗糙的。训练数据里的每个错误，都在教模型犯同样的错。模型学的是照着模式复制，而不是判断模式好坏。

## 清洗数据

训练前把数据过一遍，删掉会教坏模型的东西。

要删的例子包括：回答被截断或不完整的；回答和指令矛盾的；指令含糊不清或者根本做不到的；重复的；回答语言或格式不对的；含有冒犯或有害内容的。

```
好例子：
  指令："What is 2 + 2?"
  回答："2 + 2 equals 4."

坏例子（太含糊）：
  指令："Tell me about math."
  回答："It's cool."

坏例子（和指令矛盾）：
  指令："Give a short answer."
  回答："Let me explain this in great detail over several paragraphs..."
```

## 平衡数据

微调可能让模型失衡。如果只拿一个任务来训，模型做其他事会变差，这叫灾难性遗忘。因为每条训练数据都是某个特定任务，模型会忘了怎么正常聊天。

掺一些普通对话的例子进去，大约占数据的一成。这样模型在学新任务的同时，不会丢掉通用能力。

## 指令的写法有影响

指令文本会影响结果，换个说法，模型的表现就可能不同。如果训练时的指令都是 *Summarize this*，模型看到这几个词才会去总结。有人换成 *Give me a short version*，模型可能就认不出这也是要总结。

同一个指令要换几种说法。每个任务准备三四种不同的表达，这样模型学到的是字面背后的意图，而不是死记某个措辞。

```
"Summarize this paragraph."
"Can you summarize this?"
"Give me a summary of the following text."
"Briefly summarize what this says."
```

这四句意思一样。四种都拿来训，模型就不怕别人换说法了。

## 划分数据

把数据分成训练集和验证集，九成用来训练，一成用来评估。验证集能告诉你模型是在学任务，还是只是在背例子。

如果训练损失在降，验证损失却在升，说明模型在死记硬背，应该停止训练，减少步数或者调高 dropout。如果两个都在降，就说明方向对了。

## 一个真实的例子

下面是一个小的指令微调数据集，用的是 Alpaca 的格式。

```json
[
  {
    "instruction": "Give three tips for staying healthy.",
    "input": "",
    "output": "1. Eat a balanced diet with plenty of vegetables..."
  },
  {
    "instruction": "What are the three primary colors?",
    "input": "",
    "output": "The three primary colors are red blue and yellow."
  },
  {
    "instruction": "Describe the following city in three sentences.",
    "input": "Tokyo",
    "output": "Tokyo is the capital of Japan and one of the most..."
  }
]
```

每个例子都是一堂独立的小课。模型看到指令，学着产出对应的输出。看过几千个例子后，它也能应付从没见过的指令变体。

> 📌 **中文版注：**如果要做中文微调，可以参考国内常用的中文指令数据集，比如 BELLE、COIG、Firefly 等，在 Hugging Face 和 ModelScope 上都能搜到。

## 要记住的

微调数据就是指令-回答对，格式里要用对应基座模型专属的特殊 token。一千条好例子胜过一万条坏例子。数据要仔细清洗，因为模型只会照着模式复制，不会判断好坏。掺入通用对话，防止灾难性遗忘。指令换几种说法，让模型更稳。分出训练集和验证集，盯着模型是不是在死记硬背。

---

**上一篇：**[QLoRA 详解](03_qlora_explained.md)
**下一篇：**[全量微调](05_full_finetune.md)

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
