# 余弦预热：学习率的安排

## 是什么

余弦预热调度控制训练过程中学习率怎么变化。学习率先从很低开始升到峰值，然后沿着一条余弦曲线慢慢下降。到训练结束时，学习率已经很小，模型稳稳落进一个好的极小值。

可以想成学骑自行车。一开始骑得很慢，晃晃悠悠，找平衡的感觉。稳住之后加把劲，骑快一点。快到目的地时再放慢，准确地停下来。你不会一上来就冲刺，到终点再猛踩刹车。

余弦预热对神经网络训练做的是同一件事：开始时慢一点，让模型找到平衡；稳定后加速到全速；最后减速，轻轻落在最好的解上。

## 用在哪里

这个调度控制优化器里的学习率参数。每一步训练，调度器都会算出一个新的学习率，交给优化器。

```python
scheduler = CosineWarmupScheduler(optimizer, warmup=2000, max_steps=100000)

for step in range(max_steps):
    loss = model(batch)
    loss.backward()
    optimizer.step()
    scheduler.step()  # 每一步都更新学习率
    optimizer.zero_grad()
```

## 为什么需要它

固定学习率看起来更简单，为什么不选一个值一直训到底？有两个原因。

第一，训练初期很混乱。模型权重是随机的，梯度又大又吵。一开始学习率太大，可能把模型甩到随便哪个方向去。预热阶段让模型先站稳脚跟，再迈大步。

第二，训练后期讲究精度。训了几千步之后，模型已经接近一个好的解。这时步子太大会冲过极小值，在附近来回弹个没完。衰减阶段让模型小心地迈小步，落到最好的位置上。

固定学习率要么对开头来说太大，要么对中段来说太小。预热加衰减，才能做到开头稳、结尾准。

## 什么时候发明的

学习率预热在 2017 年最初的 Transformer 里就用上了。作者发现，没有预热的话，前几千步训练很不稳定。余弦衰减差不多同一时期出现，用来替代阶梯式衰减。阶梯式衰减在预定的时间点突然降低学习率，能用，但突然的下降会扰动模型；余弦衰减是平滑连续的。GPT-3 用了余弦预热，LLaMA 也用了，它是训练语言模型的标准做法。

> 📌 **中文版注：**余弦衰减出自 2016 年 Loshchilov 和 Hutter 的 SGDR 论文。原始 Transformer 用的其实是"线性预热 + 按步数平方根倒数衰减"，不是余弦衰减。

## 怎么工作

这个调度分三个阶段，每个阶段都是一个简单的公式。

### 阶段 1：线性预热

学习率从 0 开始，线性增加到最大值。

```python
if step < warmup_steps:
    lr = max_lr * step / warmup_steps
```

以 warmup_steps 为 2000、max_lr 为 0.0003 为例：

```
第 0 步：    lr = 0.0003 × (0 / 2000) = 0.0
第 500 步：  lr = 0.0003 × (500 / 2000) = 0.000075
第 1000 步： lr = 0.0003 × (1000 / 2000) = 0.00015
第 2000 步： lr = 0.0003 × (2000 / 2000) = 0.0003
```

每一步学习率都增加同样一点点，没有突然跳变。模型有 2000 步时间站稳，然后才到全速。

### 阶段 2：余弦衰减

预热结束后，学习率沿着余弦曲线从最大值降到最小值。

```python
if step < max_steps:
    progress = (step - warmup_steps) / (max_steps - warmup_steps)
    cosine_decay = 0.5 × (1 + cos(π × progress))
    lr = min_lr + (max_lr - min_lr) × cosine_decay
```

progress 变量在剩下的步数里从 0 走到 1，余弦函数画出一条平滑的 S 形曲线。

```
第 2000 步：   progress = 0.0，  cosine_decay = 1.0，  lr = 0.000300
第 25000 步：  progress = 0.235，cosine_decay = 0.870，lr = 0.000262
第 50000 步：  progress = 0.49， cosine_decay = 0.516，lr = 0.000160
第 100000 步： progress = 1.0，  cosine_decay = 0.0，  lr = 0.000010
```

> 📌 **中文版注：**原文这张表中间两行的数字算错了（写的是 0.75 → 0.000225 和 0.25 → 0.000075），这里按上面的公式重新算过。

学习率一开始降得慢，中间降得快，到最后又变慢。最小值通常取 0.00001，比峰值小 30 倍。结尾这么小的学习率，让模型能极其精细地打磨权重。

### 阶段 3：最小值

过了 max_steps，学习率就一直停在最小值。

```python
lr = min_lr
```

模型还在学，但慢得像冰川移动，每一步几乎没有变化。这是有意为之：模型该学的已经学完了，剩下的步数只是抛光。

## 一个小代码例子

```python
import math
import matplotlib.pyplot as plt

max_lr = 0.0003
min_lr = 0.00001
warmup_steps = 2000
max_steps = 100000

lrs = []
for step in range(max_steps):
    if step < warmup_steps:
        lr = max_lr * step / warmup_steps
    elif step < max_steps:
        progress = (step - warmup_steps) / (max_steps - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        lr = min_lr + (max_lr - min_lr) * cosine
    else:
        lr = min_lr
    lrs.append(lr)

plt.figure(figsize=(10, 4))
plt.plot(lrs)
plt.xlabel('Training Step')
plt.ylabel('Learning Rate')
plt.title('Cosine Warmup Schedule')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('lrs_curve.png', dpi=100)
print("The curve rises from 0 over 2000 warmup steps")
print("then decays along a cosine curve for 98000 steps")
print("and stays at the minimum from step 100000 onward")
```

## 曲线的形状

```
学习率
     ^
     |
0.0003 +         ....----....
     |        ..              ..
     |      ..                  ..
     |    ..                      ....
     |  ..                            .............
     |..                                            ...........
0.0  +----+----+----+----+----+----+----+----+----+----+---->
     0   10k  20k  30k  40k  50k  60k  70k  80k  90k  100k
                             训练步数
```

曲线在预热阶段陡峭上升，在峰值附近停留一阵，然后开始平缓下降，中段加速，末尾变平。最小值正好在最后一步训练时到达，不早也不晚。

> 📌 **中文版注：**这张字符画只是示意。按上面的参数，预热只占前 2000 步（还不到横轴第一格），实际画出来几乎是一下子冲到峰值，然后马上开始下降。

## 要记住的

余弦预热调度控制整个训练过程的学习率：从 0 预热到峰值，然后沿余弦曲线衰减到最小值。整个过程平滑连续，没有突然下降。

预热防止训练初期梯度混乱时出现不稳定，衰减让模型在接近解的时候能精细调整。两者结合，训练既稳又准。每个现代语言模型都用这种调度。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
