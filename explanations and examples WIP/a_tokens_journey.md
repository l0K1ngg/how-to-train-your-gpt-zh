# 一个 token 的旅程：一句话走完整个 GPT

这是一句话的故事。我们从它以原始文本的身份进入模型开始，一直跟到模型预测出下一个词为止。每一步都会讲清楚，每个数字都有出处。读完你就能看到，架构里的每个零件是怎么配合起来干活的。

## 这句话

```
"The cat sat on the mat"
```

（猫坐在垫子上。）

六个词，加一个句号，这就是我们的实验对象。我们想让模型读完这句话，预测下一个词是什么。也许是 *comfortably*（舒舒服服地），也许是 *quietly*（静静地），也许是 *and*（然后）。模型现在还不知道，它会一步一步算出来。

## 第 1 步：分词

模型做的第一件事，是把句子切成 token。我们的分词器和 GPT-2 用的是同一套 BPE 词表，一共 50257 个 token。每个 token 是一小段文本：常见的词有自己的 token，标点也有自己的 token。

```
"The cat sat on the mat."
    ↓  tokenizer
[464, 3797, 3332, 319, 262, 2603, 13]
```

七段文本，七个 token。464 是首字母大写的 *The*，3797 是 *cat*，3332 是 *sat*，319 是 *on*，262 是小写的 *the*，2603 是 *mat*，13 是句号。每个 token 只是一个数字，模型此时还不知道这些数字代表什么。

> 📌 **中文版注：** 我们用 GPT-2 分词器实测过，ID 完全对得上。有个细节：除了 `The`，其余几个词的 token 都**带着前面的空格**（分词器里显示为 `Ġcat`、`Ġsat`……），所以 3797 准确地说是 ` cat`，不带空格的 `cat` 是另一个 token（9246）。
>
> 换成中文「猫坐在垫子上。」差别就大了：GPT-2 要切成 **14** 个 token，「猫」「坐」「在」「垫」都被拆成 2～3 个不成字的字节碎片，只有「子」「上」「。」是完整的；Qwen2.5 的分词器只要 **6** 个：`猫 / 坐在 / 垫 / 子 / 上 / 。`。这就是为什么中文模型都要自己训练词表，详见 [bpe_tokenization.md](bpe_tokenization.md)。

## 第 2 步：查嵌入表

模型里有一张巨大的查找表，50257 行，每行是一个 768 维的向量。第 3797 行是 *cat* 的向量，第 2603 行是 *mat* 的向量。模型拿每个 token ID 去查表，取出对应的向量。

```
Token 464 ("The"):  [ 0.023, -0.451,  0.789, ..., -0.102]  (768 numbers)
Token 3797 ("cat"): [ 0.019, -0.443,  0.795, ..., -0.098]
Token 3332 ("sat"): [-0.231,  0.567, -0.334, ...,  0.445]
Token 319 ("on"):   [ 0.891,  0.112, -0.334, ...,  0.567]
Token 262 ("the"):  [ 0.773, -0.219,  0.441, ..., -0.332]
Token 2603 ("mat"): [ 0.445, -0.667,  0.223, ..., -0.111]
Token 13 ("."):     [-0.123,  0.456, -0.789, ...,  0.234]
```

（每行 768 个数。）

现在我们有了一个 7 × 768 的矩阵：7 行，768 列。它就是第一个 Transformer 块的输入。

此时这些向量是随机的，因为模型刚初始化，*cat* 和 *dog* 在向量空间里还离得很远，训练会解决这个问题。但即便是现在，模型也已经能处理它们：向量有了，形状对了，计算就能跑起来。

> 📌 **中文版注：** 本文按 GPT-2 small 的尺寸讲：768 维、12 块、每块 12 个头。本仓库 `main.py` 默认配置小得多（256 维、4 块、每块 4 个头），每个头同样是 64 维，流程一模一样。另外表里的数字是示意，随机初始化（标准差 0.02）的真实数值会小得多。

## 第 3 步：第一个 Transformer 块

模型有 12 个 Transformer 块，每块做同样的两件事：先是注意力，让每个词和其他词"交流"；再是前馈网络，让每个词消化自己听到的东西。

### 第 3a 步：多头注意力

奇迹发生在注意力这一步。*sat*（坐）需要搞清楚自己在这句话里扮演什么角色。它应该看 *The* 和 *cat*，因为它们说明了谁在坐；还应该看 *on*、*the*、*mat*，因为它们说明了坐在哪里；它还应该看句号，因为句号说明句子要结束了。

> 📌 **中文版注：** 这里原文有个大问题：GPT 是**只看前文**的模型，因果掩码让 *sat* 只能看到它自己和它前面的 *The*、*cat*，**看不到**后面的 *on the mat.*。这一段和下面的打分表，把后面的词也算进去了，那是 BERT 这类双向模型的做法（见 [causal_masking.md](causal_masking.md) 和 [encoder_decoder_architectures.md](encoder_decoder_architectures.md)）。在 GPT 里，*sat* 只有到了后面的位置，信息才会被 *on*、*mat* 这些词"回头取用"。下面的表请当作"如果不加掩码会怎样"的示意。

注意力机制有 12 个头，每个头从不同角度看这句话：一个头可能关注主谓关系，一个头关注介词短语，还有一个头关注句子边界。

对其中一个头，模型拿这七个 token 做下面这些事：

首先把每个 token 投影到三个空间。Query 空间问"我在找什么"，Key 空间说"我能提供什么"，Value 空间装着"我实际的内容"。

```
For token "sat" (position 2):
Q = [ 0.34, -0.12,  0.78, ...]  (64 numbers for this head)
K = [-0.23,  0.56, -0.41, ...]  (64 numbers)
V = [ 0.67, -0.89,  0.12, ...]  (64 numbers)
```

（"sat" 在第 2 位，这个头里 Q、K、V 各 64 个数。）

然后它去问其他每个 token：我的 Query 和你的 Key 有多匹配？这就是注意力分数。分数高，说明 *sat* 很想要这个 token 提供的东西；分数低，说明 *sat* 不太在乎它。

下面是 *sat* 对每个 token 算出的分数。这是 softmax 之前的原始分数，越大越好。

```
sat attending to "The" (pos 0): score = 0.42  (subject of the sentence)
sat attending to "cat" (pos 1): score = 0.78  (who is doing the sitting)
sat attending to "sat" (pos 2): score = 0.15  (itself, always some self attention)
sat attending to "on"  (pos 3): score = 0.31  (where the sitting happens)
sat attending to "the" (pos 4): score = 0.22
sat attending to "mat" (pos 5): score = 0.28  (the object under the cat)
sat attending to "."   (pos 6): score = 0.05  (punctuation, least important)
```

（括号里依次是：句子的主语、谁在坐、自己（总会有一些自注意力）、坐在哪里、（无）、猫身下的东西、标点最不重要。）

*cat* 得分最高，这很合理：动词 *sat* 需要知道是谁在坐，*cat* 是主语。*on* 和 *mat* 也相关，但没那么关键。句号对理解这个动作没什么用。

这些分数要除以 64 的平方根，也就是 8，防止数值太大。然后 softmax 把它们变成百分比。

```
After softmax:
sat attending to "The": 0.18  (18 percent attention)
sat attending to "cat": 0.35  (35 percent)
sat attending to "sat": 0.10  (10 percent)
sat attending to "on":  0.13  (13 percent)
sat attending to "the": 0.11  (11 percent)
sat attending to "mat": 0.12  (12 percent)
sat attending to ".":   0.01  (1 percent)
Total: 1.00 (100 percent)
```

> 📌 **中文版注：** 这组百分比和上面的分数对不上，是示意数字。真按"分数 ÷ 8 再 softmax"算，七个分数之间差距太小，结果几乎是平均分配：约 [0.145, 0.151, 0.140, 0.143, 0.141, 0.142, 0.138]。加上因果掩码、只剩前三个词的话，是 [0.33, 0.35, 0.32]。真实模型里能拉开差距，是因为 64 维点积算出来的原始分数本身就大得多。

接着模型用这些百分比去混合 Value 向量。*sat* 的新表示，就是所有 Value 的加权混合。

```
New sat = 0.18 × V_The + 0.35 × V_cat + 0.10 × V_sat
        + 0.13 × V_on  + 0.11 × V_the + 0.12 × V_mat
        + 0.01 × V_period
```

新的 *sat* 里装着 *cat*、*on* 和 *mat* 的信息，它知道了自己的主语和宾语。它不再只是 *sat* 这个词，而是"这句话里的 *sat*"。

每个 token 都会经历同样的过程。*mat* 回头看到 *on* 和 *the*，意识到自己在一个介词短语里；*The* 看到 *cat*，意识到自己在修饰一个名词。每个 token 都从其他 token 那里获得了上下文。

> 📌 **中文版注：** 同样受因果掩码限制，*The* 在第 0 位，什么都"看"不到，只能看自己，所以它无法在这一层知道后面是 *cat*。*mat* 回头看 *on*、*the* 是对的。

### 第 3b 步：前馈网络

做完注意力，每个 token 都混入了其他 token 的信息。接下来每个 token 要独立"消化"刚学到的东西。前馈网络对每个 token 单独处理，用的是同一套权重。

前馈网络把维度从 768 扩展到 3072，再压回 768，中间用 SwiGLU 激活。门控决定哪些信息保留、哪些丢掉。

```
For token "sat":
Input:  [0.45, -0.23, 0.67, ..., -0.11]  (768 numbers, context aware from attention)
Expand: multiply by W1 (768 → 3072)
Gate:   multiply by W2 (768 → 3072) then apply gate
Combine: SiLU(expand) × gate  (element wise multiply)
Project: multiply by W3 (3072 → 768)
Output: [0.41, -0.28, 0.71, ..., -0.09]  (768 numbers, further processed)
```

（输入：注意力处理后带上下文的 768 维向量 → 扩展：乘 W1 → 门：乘 W2 → 合并：SiLU(扩展) × 门，逐元素相乘 → 投影：乘 W3 回到 768 维 → 输出。）

这和本仓库 `main.py` 的写法一致：`self.w3(F.silu(self.w1(x)) * self.w2(x))`，详见 [swiglu.md](swiglu.md)。

前馈网络的输出不会直接替换原值，残差连接会把原始输入加回来。这就是梯度的"高速公路"：就算前馈网络输出了一堆垃圾，原始信号也还能传过去。

```
Final output for this block = input + FFN_output
                             = [0.45, -0.23, ..., -0.11] + [0.41, -0.28, ..., -0.09]
                             = [0.86, -0.51, ..., -0.20]
```

token 被更新了，带的信息比之前更多。原来的意思还在，只是被打磨得更精细了。

> 📌 **中文版注：** 原文省略了一步：本仓库是 Pre-Norm 结构，注意力和前馈网络之前**各有一次 RMSNorm**，注意力那里也有一条残差。`main.py` 里的完整写法是：
> ```python
> x = x + self.attention(self.norm1(x), mask)
> x = x + self.ffn(self.norm2(x))
> ```
> 详见 [pre_norm.md](pre_norm.md)、[rmsnorm.md](rmsnorm.md) 和 [residual_connections.md](residual_connections.md)。

## 第 4 步：穿过剩下的块

同样的过程再重复 11 次。每过一块，token 之间的理解就更深一点：注意力模式越来越复杂，前馈网络补充的细节越来越多。

到第 12 块时，*sat* 的表示已经和最初的嵌入完全不一样了。它被对主语 *cat* 的注意力塑造过，被对宾语 *mat* 的注意力塑造过，还经过了 12 个前馈网络的处理。最初的 768 个数，变成了另外 768 个数，编码了模型对"这一处 *sat*"所知道的一切。

## 第 5 步：预测下一个词

最后一个 Transformer 块之后，模型再做一次 RMSNorm，把表示整理干净。然后把**最后一个 token** 的向量投影回词表空间。

```
Vector for "." (position 6, the last token):
[0.12, -0.34, 0.56, ..., -0.78]  (768 numbers)

Project to vocabulary:
Multiply by the LM head weight matrix (768 × 50257)
Result: 50257 numbers. One score for every possible next token.
```

（取最后一个 token「.」（第 6 位）的 768 维向量，乘以 768 × 50257 的输出层权重矩阵，得到 50257 个数，每个可能的下一个 token 一个分数。）

本仓库的输出层和嵌入表共用同一个矩阵（`self.token_embedding.weight = self.lm_head.weight`），见 [weight_tying.md](weight_tying.md)。

这 50257 个数叫 logits。logit 最高的那个，就是模型对下一个词的最佳猜测。来看排名靠前的五个：

```
Token 13  ("."):    logit = -0.23  (the model could predict another period)
Token 290 (" and"): logit = 2.34   (and then what happened next)
Token 3797 ("cat"): logit = -1.45  (unlikely to repeat cat here)
Token 198 ("\n"):   logit = 3.12   (start a new paragraph)
Token 50256 ("<|endoftext|>"): logit = 4.56  (end the document)
```

（括号里依次是：可能再来一个句号；然后发生了什么；这里不太会重复 cat；另起一段；文档结束。）

最高分是 4.56，属于"文本结束"token，说明模型认为这句话已经完整了。第二高是换行，3.12；第三是 *and*，2.34。

如果用贪心采样，就直接选最高的。模型输出"文本结束"token，生成停止，这句话就结束了。

如果用温度 0.8，概率会更分散，模型可能会选 *and*，故事就继续下去：

```
"The cat sat on the mat. And then it stretched and yawned..."
```

（猫坐在垫子上。然后它伸了个懒腰，打了个哈欠……）

> 📌 **中文版注：** 这里原文说反了。温度**低于 1** 会让分布**更尖**，更偏向最高分的选项；温度**高于 1** 才会让分布更分散。按上面的 logits，温度 0.8 时选中"文本结束"的概率反而比温度 1 时更高。想让 *and* 有更多机会被选中，应该调高温度。详见 [sampling.md](sampling.md)。

如果用温度 1.5 加 top-k 50，模型就会发挥创意：

```
"The cat sat on the mat. Quietly watching the birds through the window..."
```

（猫坐在垫子上。静静地看着窗外的鸟……）

下一个词选什么，取决于采样参数。但模型的原始预测，也就是 logits，始终是同一组：模型始终认为最可能的接续是结束这句话。采样参数决定的是听从这个建议，还是去探索其他可能。

## 刚才发生了什么

一句话，七个 token。经过分词，经过嵌入，经过 12 个各含注意力层和前馈层的 Transformer 块，经过最后的归一化，经过输出投影。模型读完这句话，理解了它，并预测出了接下来的内容。

让预测成为可能的是注意力。动词 *sat* 之所以能理解主语 *cat*，是因为注意力让它能回头看前面的每个词。前馈网络让理解更精细，残差连接让梯度一路畅通。

不管模型是 12 层还是 96 层，嵌入维度是 768 还是 12288，我们追踪的每一步都一样。数学不变，只是数字变大了。这句话、这七个 token 经历的过程，就是每个现代语言模型每天要重复几十亿次的事。

## 模型学到了什么

在几十亿个句子上训练之后，模型的嵌入就不再是随机的了。*cat*（猫）的向量靠近了 *dog*（狗）、*pet*（宠物）和 *feline*（猫科动物），*sat*（坐）的向量靠近了 *rested*（歇着）、*perched*（栖息）和 *settled*（安顿下来）。嵌入空间自己组织成了一个个"语义街区"。

注意力模式也分了工：有些头总是回头找动词的主语，有些头追踪最近提到过哪些名词，有些头盯着标点来判断句子边界。这些模式都是从训练数据里自己长出来的，没人编程指定。模型发现了它们，是因为它们有助于预测下一个词。

前馈网络成了知识仓库。网络的某一部分可能认得 *cat* 和 *mat* 经常一起出现，另一部分可能知道讲猫的句子常常涉及坐、睡觉或者捕猎。这些关联都是训练时"烤"进权重里的。

## 要点

语言模型就是一台预测机器：给它 token，它猜下一个。其他一切都由此而来。架构是为了让预测尽可能准，训练是为了从几十亿个句子里提取规律，推理技巧是为了让生成又快又可控。

但说到底，永远是同一个故事：token 进来，注意力横向交流，前馈网络纵向处理，logits 出去，选一个，再来一遍。这就是现代 AI 的全部秘密。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
