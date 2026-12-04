# 残差连接：梯度的高速公路

## 它是什么

残差连接是一条捷径，让信息可以绕过一层。这一层不再替换输入，而是在输入上加点东西。

```
Without residual:  output = layer(input)
With residual:     output = input + layer(norm(input))
```

（没有残差：输出 = 层(输入)；有残差：输出 = 输入 + 层(归一化(输入))。）

可以想成改文章。没有残差连接，就是把原稿扔掉，重写一版全新的；有残差连接，就是保留原稿，只在上面做小修改。原稿一直垫在下面，改动是一点点加上去的。

> 📌 **中文版注：** 更贴切的说法是「批注模式」：每一层只负责在原文旁边加批注，原文本身一个字都不删。

这看起来是个小差别，却是让深度神经网络成为可能的最重要的设计。没有残差连接，网络超过二十层左右就训不动；有了它，几百层甚至上千层的网络都能训。这不是方便不方便的问题，而是模型能学习和模型什么都学不会的区别。

## 用在哪里

残差连接包在 Transformer 块的每个子层外面：每个注意力层有一个，每个前馈层有一个。12 个块的模型就有 24 个残差连接。

```
Transformer Block:
  x → RMSNorm → Attention → +x  ← residual here
    → RMSNorm → SwiGLU   → +x  ← residual here
```

（Transformer 块：x 先经过 RMSNorm 和注意力，再加回 x；然后经过 RMSNorm 和 SwiGLU，再加回来。两个「+x」就是残差。）

没有这两个加号，模型就训不起来：前几层收不到梯度信号，永远不会更新，模型就永远卡在随机权重上。

## 为什么需要它：梯度消失问题

要明白残差连接为什么重要，得先明白神经网络是怎么学习的。

模型做出预测、猜错了，就算出一个 loss。然后它要问：每个权重对这个 loss 贡献了多少？这个问题从最后一层往回传，一直传到第一层。每经过一层，信号都要乘上一个数，也就是这一层的梯度。

如果这个数小于 1，信号每过一层就缩小一点。往回传 10 层，信号就很小了；20 层，小到几乎看不见；100 层，基本就是 0。最前面的几层完全收不到学习信号，永远停留在随机状态。

```
Gradient at layer 1 = gradient at layer 100 × w₁ × w₂ × ... × w₉₉

If each weight is 0.5:
Gradient at layer 1 = gradient at layer 100 × 0.5⁹⁹
                    = gradient at layer 100 × 0.00000000000000000000000000000016
                    ≈ 0
```

> 📌 **中文版注：** 0.5⁹⁹ 约等于 1.6 × 10⁻³⁰，上面那串小数少写了一个 0（写成了 1.6 × 10⁻³¹）。数量级差十倍，结论不变：约等于 0。

这就是梯度消失问题，也是深层网络几十年来都训不动的原因。研究者试过更大的计算机、更好的优化器，都没用：一串小于 1 的数连乘，结果总会趋近于 0。

残差连接的解法是多加一条路。梯度可以像以前一样穿过这一层往回走，也可以完全跳过这一层，直接到达输入。

```
Without residual:
  output = layer(input)
  gradient path: input ← layer ← loss (must go through layer)

With residual:
  output = input + layer(input)
  gradient path: input ← loss (direct path, always gradient of 1.0)
                input ← layer ← loss (indirect path, may be small)
```

（没有残差：梯度必须穿过这一层。有残差：一条直通路径，梯度恒为 1.0；一条穿过层的间接路径，梯度可能很小。）

直通路径的梯度永远正好是 1.0。不管这一层的梯度多小，直通路径都能保证每一层至少收到一些学习信号，信号不会完全消失。

> 📌 **中文版注：** 严格说，总梯度是「1 + 这一层的梯度」，两条路径的贡献是相加的，如果这一层的梯度是负的，加起来也可能小于 1，甚至抵消。所以「至少 1.0」说得太满了，更准确的说法是：梯度不再是一长串小数连乘，而是有一项「1」始终在里面，深层网络因此不会系统性地消失。下面梯度测试打印出的 0.2314 就小于 1。

## 什么时候发明的

残差连接是 2015 年微软的研究者在一篇图像识别论文里提出的。他们证明，带残差的 152 层网络比不带残差的 19 层网络效果更好。2017 年 Transformer 的作者采用了这个想法。如今，不管什么架构，几乎所有深度学习模型都在用残差连接。

> 📌 **中文版注：** 这篇论文是《Deep Residual Learning for Image Recognition》（ResNet），作者何恺明、张祥雨、任少卿、孙剑，当时都在**微软亚洲研究院（北京）**。ResNet 拿下了 2015 年 ImageNet 比赛冠军和 CVPR 2016 最佳论文，是史上被引用最多的论文之一。同年稍早，Srivastava 等人的 Highway Network 也提出了带门控的捷径连接，思路接近。

## 怎么运作：一个具体例子

我们跟着一个数，看它怎么流过残差连接。

### 没有残差

```
Input x = 2.0

The attention layer processes it:
attention_output = 0.1

Final output = 0.1
```

（输入 x = 2.0；注意力层处理后输出 0.1；最终输出 = 0.1。）

原来的 2.0 完全没了，被这一层替换掉了。如果这一层输出的是垃圾，垃圾就成了下一层的输入。垃圾进，垃圾出。

### 有残差

```
Input x = 2.0

RMSNorm normalizes it: norm(x) = 1.5
The attention layer processes it: attention(norm(x)) = 0.1

Final output = x + attention(norm(x))
             = 2.0 + 0.1
             = 2.1
```

（输入 x = 2.0；RMSNorm 归一化得到 1.5；注意力层处理得到 0.1；最终输出 = 2.0 + 0.1 = 2.1。）

原来的 2.0 保住了，这一层只加了 0.1 的小修正，输出和输入非常接近。就算这一层输出了垃圾，残差连接也会把好的输入传下去。模型能挺过一个坏掉的层。

### 这对学习意味着什么

模型不需要在每一层都从零学出正确的输出，只需要学对输入做什么**改动**。这是个简单得多的问题。

```
Learning target without residual: "Produce the number 2.1"
Learning target with residual:    "Add 0.1 to the input"
```

（没有残差的学习目标：「输出 2.1 这个数」；有残差的学习目标：「给输入加 0.1」。）

第二个目标更容易，因为这一层一开始的输出就接近 0。初始化时权重都很小，大多数神经网络层的输出都非常接近 0，所以残差块一开始就像一个恒等函数，什么都不改。训练过程中，模型再学着加上有意义的增量。这种结构让模型天然倾向于保留输入、在上面做小改进，这正是我们想要的。

> 📌 **中文版注：** 有些实现会把这个思路做得更彻底：GPT-2 把每个残差分支最后一层的初始化再缩小 1/√(2 × 层数)，让深层模型一开始更接近恒等函数。本仓库的 `main.py` 没有做这一步。

## 一个小代码示例

```python
import torch
import torch.nn as nn

# 一个简单的层，分别不带和带残差
class NoResidual(nn.Module):
    def forward(self, x):
        return torch.tanh(x)  # 只有层的输出

class WithResidual(nn.Module):
    def forward(self, x):
        return x + torch.tanh(x)  # 输入加上层的输出

x = torch.tensor([2.0, -1.0, 0.5, -3.0])

no_res = NoResidual()
with_res = WithResidual()

print(f"Input:           {x}")
print(f"Without residual: {no_res(x)}")
print(f"With residual:    {with_res(x)}")
print()
print("Without residual the output is bounded between -1 and 1.")
print("The original information is lost forever.")
print()
print("With residual the output is the input plus a small correction.")
print("The original information is always preserved in the sum.")
```

运行后你会看到类似这样的输出：

```
Input:           tensor([ 2.0000, -1.0000,  0.5000, -3.0000])
Without residual: tensor([ 0.9640, -0.7616,  0.4621, -0.9950])
With residual:    tensor([ 2.9640, -1.7616,  0.9621, -3.9950])
```

不带残差的输出被压进了 -1 到 1 之间，输入大小的信息全丢了。带残差的输出保留了原值，只在上面做了小调整。

## 梯度测试

我们可以实际测一下梯度能传多远：叠很多层，看哪种做法能让梯度活下来。

```python
import torch
import torch.nn as nn

x = torch.tensor([1.0], requires_grad=True)
layer = nn.Linear(1, 1)

# 叠 50 层，不带残差
current = x
for _ in range(50):
    current = torch.tanh(layer(current))

current.backward()
print(f"Gradient after 50 layers WITHOUT residuals: {x.grad.item():.10f}")

# 叠 50 层，带残差
x.grad = None
current = x
for _ in range(50):
    current = current + torch.tanh(layer(current))

current.backward()
print(f"Gradient after 50 layers WITH residuals:    {x.grad.item():.4f}")
```

运行后你会看到类似这样的输出：

```
Gradient after 50 layers WITHOUT residuals: 0.0000000000
Gradient after 50 layers WITH residuals:    0.2314
```

不带残差，梯度过了 50 层就完全消失了，第一层什么都学不到。带残差，梯度依然健康，每一层都能学。

> 📌 **中文版注：** 自己跑的时候，数字多半和上面不一样，有两个原因：一是代码没有设随机种子，`nn.Linear(1, 1)` 的权重每次都不同；二是这 50「层」其实是**同一个**线性层反复用了 50 次。带残差时，每层的梯度因子是 1 + w × tanh′(·)，权重 w 为正时大于 1，50 次连乘可能得到一个很大的数（梯度爆炸），w 为负时则可能小于 1。想看稳定的对比，在开头加 `torch.manual_seed(0)`，并且多换几个种子看看。

## 心智模型

把深度神经网络想成在学一个复杂的函数，比如「读懂这段文字」。没有残差，每一层都得从原始输入出发，从零把整件事搞明白，这很难。

有了残差，每一层只需要学「完美输出」和「当前输出」之间的**差**。第一层学一点，第二层再细化，第三层继续细化，每一层都在前面的基础上做一点改进。这就像雕刻：从一块石头开始，凿一点，再凿一点，最后得到一座雕像。你从来没扔掉原来的石头，只是在不断打磨它。

## 需要记住的

残差连接让输入绕过每一层，再加到输出上。这给梯度开了一条直通路径，往回传遍整个网络时，不用在每一步都乘上一个小数。

没有残差连接，深层网络会梯度消失，训不起来；有了残差连接，梯度能穿过几百层依然存活。这就是为什么 GPT-3 可以有 96 层还能有效学习：梯度的高速公路从最后一层一直通到第一层。

解法只是一个加号：输出等于输入加上层的输出。就这一个加法，让深度学习成为可能。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
