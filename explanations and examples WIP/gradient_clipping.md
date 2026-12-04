# 梯度裁剪：防止训练"爆炸"

## 是什么

梯度裁剪是一张安全网。训练时，模型会算出每个权重该怎么改才能让损失变小，这些"修改指令"就叫梯度。有时某个梯度会变得特别大：训练数据里某一条特别的样本，像冲击波一样穿过整个网络，权重一下子跳出去老远，模型掉下悬崖，跑到一个损失大得离谱的地方，训练就毁了。

梯度裁剪的规则是：梯度不许超过某个上限。如果所有梯度合起来的总大小太大，就把它们按同样的比例缩小，直到不超过上限。更新的方向不变，只限制步子的大小。模型迈的是安全的小步，不是乱跳。

## 用在哪里

梯度裁剪发生在优化器更新权重之前。这时梯度已经算好，马上要拿去改模型。梯度裁剪就在这一刻检查它们，把太大的拉回来。

```python
loss.backward()  # 计算梯度
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()  # 用裁剪后的梯度更新
```

就一个函数调用。一行代码，可能帮你省下好几个小时白跑的训练。

## 为什么需要它

语言模型是在文本上训练的，有些文本很不寻常。比如一句话里有个很罕见的词，模型从没见过，这句话的损失就很高，反向传回来的梯度也很大。如果优化器直接用这么大的梯度去更新，模型的权重会跳到一个完全不同的状态，过去一千步学到的东西，被一句怪句子一笔勾销。

没有梯度裁剪，训练损失曲线上会出现尖刺：长时间稳步下降，然后突然一跳，损失翻两三倍。每次尖刺之后模型都得慢慢恢复，有时根本恢复不过来。梯度太大，权重去了一个回不来的地方，从此只会输出垃圾。

有了梯度裁剪，损失曲线是平滑的。那句怪句子产生的梯度还是比平常大，但会被裁到一个安全的大小。模型朝正确方向迈了一步比平常稍大的步子，而不是一次灾难性的跳跃，训练照常继续。

## 什么时候发明的

从 1990 年代循环神经网络（RNN）的早期起，人们就在用梯度裁剪了。RNN 一步一步地处理序列，每一步梯度都要连乘一次，所以出了名地容易梯度爆炸。解决办法很简单：给梯度设个上限。这招后来被沿用到 Transformer 上，尽管 Transformer 没有同样的连乘问题。事实证明，任何深层网络都能从这道保险里受益。

> 📌 **中文版注**：梯度裁剪真正普及开来，一般认为是 2012~2013 年 Mikolov、Pascanu 等人在 RNN 训练上的工作，特别是 Pascanu 等的《On the difficulty of training recurrent neural networks》（2013），按范数裁剪就是这篇提出的。说"1990 年代就在用"不太准确。

## 怎么工作

标准做法是按范数裁剪：不是一个个裁每个梯度，而是把所有梯度合起来量一个总大小，整体一起裁。这样不同梯度之间的相对大小保持不变：一个参数需要大更新、另一个需要小更新，裁剪之后两者的比例还是一样。

### 第 1 步：量出梯度的总大小

算所有梯度的 L2 范数，也就是所有梯度平方加起来再开根号。

```python
total_norm = 0.0
for p in model.parameters():
    if p.grad is not None:
        total_norm += p.grad.norm(2).item() ** 2
total_norm = total_norm ** 0.5
```

如果模型有一百万个参数，平均梯度是 0.01，总范数大约是 10。总范数 10 还好办，10000 就危险了。

> 📌 **中文版注**：原文这里写的是"约 100"。按定义算：√(1,000,000 × 0.01²) = √100 = 10，这里已改正。

### 第 2 步：需要的话就裁

如果总范数超过允许的最大值，就把每个梯度都乘以同一个缩小系数。

```python
max_norm = 1.0
if total_norm > max_norm:
    scale = max_norm / total_norm
    for p in model.parameters():
        if p.grad is not None:
            p.grad *= scale
```

比如总范数是 10，上限是 1，那每个梯度都除以 10。更新方向不变，只是步子变小了。

### 为什么上限取 1.0

1.0 是训练 Transformer 的常用值，是试出来的。取 0.1 这样的小值，模型只能迈小碎步，训练太慢；取 10.0 这样的大值，大多数时候梯度范数本来就不到 10，起不到保护作用。1.0 正好能拦住危险的尖刺，又不干扰正常的训练步。

## 一个小代码例子

```python
import torch
import torch.nn as nn

# 建一个小模型，造一些梯度
model = nn.Linear(10, 10)
loss = model(torch.randn(1, 10)).sum()
loss.backward()

# 裁剪前看一下梯度范数
total_norm = 0.0
for p in model.parameters():
    if p.grad is not None:
        total_norm += p.grad.norm(2).item() ** 2
total_norm = total_norm ** 0.5

print(f"Gradient norm before clipping: {total_norm:.4f}")

# 裁剪
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# 裁剪后再看
total_norm_after = 0.0
for p in model.parameters():
    if p.grad is not None:
        total_norm_after += p.grad.norm(2).item() ** 2
total_norm_after = total_norm_after ** 0.5

print(f"Gradient norm after clipping:  {total_norm_after:.4f}")
print(f"Clipped: {total_norm > 1.0}")
```

> 📌 **中文版注**：在本教程自己的训练日志里也能看到梯度裁剪的作用。用了混合精度（GradScaler）时要注意，必须先 `scaler.unscale_(optimizer)` 再裁剪，否则裁的是放大过的梯度。main.py 的 `train` 函数就是这么写的，可以对照着看。

## 不用它会怎样

训练语言模型不加梯度裁剪，等于玩火。大部分步骤没事，梯度很小，模型照常学习。但迟早会碰到一批产生大梯度的文本，损失突然飙高。运气好，模型能恢复；运气不好，这次尖刺把权重推到一个每一步都产生大梯度的区域，损失一路发散到无穷大，这次训练就白跑了。

梯度裁剪不损失模型效果，没有副作用。它是纯粹的保险措施，专防一种少见但致命的故障。正式的训练都会用它。

## 要记住的

梯度裁剪限制模型权重在一步训练里能改多少。梯度太大时，按比例缩到一个最大范数以内。训练 Transformer 时，这个上限一般取 1.0。

一个函数调用，没有副作用，专防能毁掉整次训练的故障。每次都用上。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
