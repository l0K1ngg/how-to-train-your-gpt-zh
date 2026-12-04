# 编码器、解码器和编码器-解码器：Transformer 的三大家族

## 简单说

搭 Transformer 有三种方式。仅解码器（decoder-only）模型，比如 GPT，一次生成一个 token，只能看到前面的内容。仅编码器（encoder-only）模型，比如 BERT，一次看完整个输入，前后两个方向都能看，能理解文本但不能生成。编码器-解码器（encoder-decoder）模型，比如 T5，用编码器读完整个输入，再用解码器生成输出，专为「把一段文本变成另一段文本」的任务而设计。

本教程搭的是仅解码器模型，和 GPT、LLaMA、Mistral 同一种架构。这篇说明为什么这么选，以及另外两种是做什么的。

## 仅解码器（GPT 家族）

### 长什么样

```
Input: "The cat sat on the"
  → Token embedding
    → Causal attention (can only look backward)
      → Feed forward
        → Repeat N times
          → Output projection
            → Predict next token: "mat"
```

（输入 → token 嵌入 → 因果注意力（只能往回看）→ 前馈层 → 重复 N 次 → 输出投影 → 预测下一个 token。）

关键是因果掩码：每个 token 只能关注它前面的 token。第 5 个 token 能看到第 0 到第 4 个，看不到第 6 个，因为第 6 个还没写出来。

### 怎么训练

仅解码器模型用「预测下一个 token」来训练：给模型看一串 token，让它预测每一个的下一个，模型学会猜接下来是什么。这叫自回归训练。

```
Training example:
  Input:  [The, cat, sat, on, the]
  Target: [cat, sat, on, the, mat]

  The model sees "The" and must predict "cat"
  The model sees "The cat" and must predict "sat"
  The model sees "The cat sat" and must predict "on"
  ... and so on
```

（模型看到 The，要预测 cat；看到 The cat，要预测 sat；看到 The cat sat，要预测 on；依此类推。）

每次预测都只用过去的 token，模型永远看不到未来。训练时由因果掩码保证这一点；生成时不需要掩码，因为未来的 token 根本还不存在。

> 📌 **中文版注：** 生成时「不需要掩码」只在用了 KV 缓存、每步只送入一个新 token 时成立。处理提示词（一次送入多个 token）时，仍然需要因果掩码。本仓库 `main.py` 的 `generate()` 每一步都把整段序列重新送进模型，掩码一直在起作用。

### 擅长什么

生成文本：写故事、回答问题、聊天、补全代码，任何一次产出一个 token 的任务。

仅解码器模型是万能工具，规模够大、训练数据合适，几乎什么都能做。GPT-3 在 2020 年证明了这一点：它只被训练来预测下一个词，却能翻译、摘要、回答问题。它是隐式学会这些技能的，因为训练数据里本来就有翻译、摘要和问答的例子。

### 为什么我们选它

仅解码器模型最容易搭、最容易训：一个任务，预测下一个 token；一种结构，因果注意力的输出接一个前馈网络。没有单独的编码器，也没有编码器和解码器之间的交叉注意力，就是一叠相同的块。

它们的扩展性也最好。从 GPT-2 到 GPT-3 再到 GPT-4，每一次能力上的重大突破都来自仅解码器模型。结构简单，意味着所有资源都可以投到把模型做大、把数据做好上，不用在额外组件上花复杂度预算。

### 局限

仅解码器模型不能双向看完整个输入。第 5 个 token 用不上第 10 个 token 的信息，因为第 10 个还不存在。生成时这没问题，但对于一开始就拿到完整输入的理解类任务，就不是最优的。

对于分类、命名实体识别这类拿到完整输入的任务，双向模型可以从两个方向捕捉上下文，而仅解码器模型只能从左边捕捉。实际上这个影响没有想象的大：规模够大时，仅解码器模型会学着构建能预判后文的丰富表示，来弥补缺失的右侧上下文。

## 仅编码器（BERT 家族）

### 长什么样

```
Input: "The cat sat on the [MASK]"
  → Token embedding
    → Bidirectional attention (can look everywhere)
      → Feed forward
        → Repeat N times
          → Output projection
            → Predict masked token: "mat"
```

（输入里有一个被遮住的 [MASK] → token 嵌入 → 双向注意力（哪里都能看）→ 前馈层 → 重复 N 次 → 输出投影 → 预测被遮住的 token。）

关键是双向注意力：每个 token 都能关注其他所有 token，不管位置在哪，没有因果掩码。第 5 个 token 看第 0 个和第 10 个是一样的。

### 怎么训练

仅编码器模型用掩码语言建模（masked language modeling）来训练：随机遮住输入里一定比例的 token，让模型预测被遮住的是什么。

```
Training example:
  Original: "The cat sat on the mat"
  Masked:   "The cat [MASK] on the [MASK]"
  Target:   "sat" and "mat"

  The model sees the whole sentence including words after the mask.
  It uses context from both directions to predict the hidden words.
```

（原句「The cat sat on the mat」，遮住后变成「The cat [MASK] on the [MASK]」，目标是 sat 和 mat。模型能看到整句话，包括被遮住位置后面的词，用两个方向的上下文来猜被遮住的词。）

> 📌 **中文版注：** BERT 原论文遮住的比例是 15%。中文 BERT 还有个专门的改进：如果按字遮，模型常常靠同一个词里的另一个字就能猜出来（遮住「北京」的「京」，看到「北」就猜得差不多了）。哈工大讯飞联合实验室的 Chinese-BERT-wwm 改成整词遮蔽（whole word masking），先分词，再把整个词一起遮住。

模型一次看到整个输入，可以同时利用被遮住 token **前面和后面**的信息。这和仅解码器的训练有本质区别，后者看不到未来。

### 擅长什么

理解类任务：分类、命名实体识别、答案就在给定文本里的问答、情感分析。任何输入完整、输出是一个标签或一段原文片段（而不是新生成的序列）的任务。

BERT 的嵌入一度成了表示文本的标准。好几年里，做任何 NLP 任务的最佳做法都是：拿一个预训练好的 BERT，在上面加一个小的任务头，微调几轮。这个办法之所以好用，是因为 BERT 的双向理解能捕捉到词在上下文中的丰富含义。

> 📌 **中文版注：** 这条路线今天依然活跃在 RAG（检索增强生成）里。把文档变成向量、做语义检索用的嵌入模型，比如智源的 BGE 系列，就是 BERT 式的编码器结构。

### 局限

仅编码器模型不能自回归地生成文本：没有因果掩码，也没有一次产出一个 token、并以前面输出为条件的机制。你没法用 BERT 写故事或聊天。

它还受训练目标的限制。掩码语言建模教的是填空，不是生成连贯的序列。你可以反复「遮住再预测」来生成文本，但效果通常比仅解码器模型差。

## 编码器-解码器（T5 家族）

### 长什么样

```
Input: "Translate to French: The cat sat on the mat"
  → Encoder (bidirectional attention)
    → Hidden representation of the full input
      → Decoder (causal attention + cross attention)
        → Output: "Le chat s'est assis sur le tapis"
```

（输入「翻译成法语：猫坐在垫子上」→ 编码器（双向注意力）→ 整个输入的隐藏表示 → 解码器（因果注意力 + 交叉注意力）→ 输出法语译文。）

编码器双向读完整个输入，生成一个稠密的输入表示。解码器一次一个 token 地自回归生成输出。解码器里既有像 GPT 那样的因果自注意力，也有一个交叉注意力（cross attention），用来看编码器的输出。

交叉注意力是它和仅解码器模型的关键区别。生成的每一步，解码器都能回头看完整的编码后输入，直接拿到输入的表示，不需要把输入塞进自回归的状态里。

### 怎么训练

编码器-解码器模型用序列到序列的任务来训练：给模型一个输入序列和一个目标输出序列，编码器处理输入，解码器一次一个 token 地生成输出。

```
Training example:
  Input:  "Summarize: The cat sat on the mat for three hours..."
  Target: "A cat stayed on a mat for a long time."

  The encoder reads the full input bidirectionally.
  The decoder generates "A" then "cat" then "stayed" and so on.
  At each step the decoder can cross attend to the encoder's output.
```

（输入「摘要：猫在垫子上坐了三个小时……」，目标「一只猫在垫子上待了很久」。编码器双向读完输入，解码器依次生成 A、cat、stayed……每一步都能通过交叉注意力看编码器的输出。）

训练用的是教师强制（teacher forcing）：训练时把正确的前文 token 喂给解码器，模型学的是「给定输入和正确的历史，产出下一个 token」。

### 擅长什么

序列到序列的任务：翻译、摘要，任何输入输出都是文本、但长度或结构不同的任务。

编码器-解码器模型把职责分开了：编码器专注理解输入，解码器专注生成输出。这种分工可能比仅解码器模型更高效，后者要在同一叠层里把两件事都做了。

### 局限

编码器-解码器模型更复杂：两叠层，中间还有交叉注意力。在通用语言任务上，达到同样的质量需要更多参数。这种结构是为序列到序列任务专门设计的，做开放式生成没那么灵活。

仅解码器模型的崛起，让编码器-解码器架构没那么流行了。足够大的仅解码器模型，可以隐式地完成编码器-解码器显式做的那种分工。GPT-3 在翻译和摘要上证明了这一点：仅解码器模型在一叠层里既理解了输入，又生成了输出。

## 为什么本教程教仅解码器

仅解码器模型是现代 AI 的基础。ChatGPT 是仅解码器模型，Claude 是仅解码器模型，LLaMA 和 Mistral 也是。理解它们怎么工作，就是理解有史以来最强大的 AI 系统背后的架构。

> 📌 **中文版注：** 严格说，ChatGPT 和 Claude 的架构细节都没有公开，「仅解码器」是业内普遍的推断。开源的 LLaMA、Mistral、Qwen、DeepSeek 都明确是仅解码器。国内还有个值得一提的变体：清华和智源 2021 年提出的 GLM，用「自回归填空」把双向理解和自回归生成统一在一个模型里，早期的 ChatGLM-6B 就基于这个思路。

这种结构也最简单：一叠块，一种带因果掩码的注意力，一个训练目标，预测下一个 token。正因为简单，它是最好的学习起点。理解了仅解码器 Transformer，任何 Transformer 变体你都能看懂。

仅编码器模型仍然用得很广。BERT 及其变体支撑着搜索引擎、分类系统和信息检索。但它们不能生成文本。理解它们对特定应用有用，但对构建生成式 AI 不是必需的。

编码器-解码器模型越来越少见了。它和仅解码器的性能差距在缩小，大多数实际场景下，一个大的仅解码器模型在同样的任务上能追平甚至超过编码器-解码器模型，额外的复杂度越来越难说服人。

## 各自什么时候用

```
Do you need to generate new text token by token?
  → Decoder-only (GPT, LLaMA, Mistral)

Do you need to understand text and produce a label or classification?
  → Encoder-only (BERT, RoBERTa, DeBERTa)

Do you need to transform text from one form to another and want the
best possible quality for a specific task?
  → Encoder-decoder (T5, BART)

Do you want one architecture that can do everything reasonably well
and is simple to understand and build?
  → Decoder-only
```

| 你的需求 | 选择 |
|---|---|
| 一个 token 一个 token 地生成新文本 | 仅解码器（GPT、LLaMA、Mistral、Qwen） |
| 理解文本，输出标签或分类 | 仅编码器（BERT、RoBERTa、DeBERTa，中文常用 Chinese-BERT-wwm、MacBERT） |
| 把文本从一种形式变成另一种，并希望在特定任务上质量最好 | 编码器-解码器（T5、BART，中文有 mT5） |
| 一种什么都能做得不错、又容易理解和搭建的架构 | 仅解码器 |

## 需要记住的

仅解码器模型只用过去的上下文，一次生成一个 token，用预测下一个 token 来训练。这是 GPT 家族，也是整个教程教的东西。

仅编码器模型用完整上下文双向理解文本，用掩码语言建模来训练。这是 BERT 家族，不能生成文本。

编码器-解码器模型把两者结合：编码器双向读输入，解码器自回归地生成输出，并通过交叉注意力看编码器。这是 T5 家族，专为序列到序列任务而建。

三者用的都是同样的积木：注意力、前馈网络、残差连接、归一化。差别主要在注意力掩码的形状和训练目标（编码器-解码器还多了交叉注意力）。掌握了仅解码器架构，你就掌握了所有现代语言模型的基础。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
