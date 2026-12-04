# 混合精度训练：提速但不掉点

## 它是什么

混合精度训练在训练时同时用两种数字格式。大部分运算用 bfloat16，这种格式更紧凑，占内存少、算得快；少数关键运算用 float32，也就是更精确的标准格式。两者混用，就同时拿到了紧凑格式的速度和标准格式的精度。

可以想成拎菜。一件件拿在手里，每件都能照顾到，这是 float32；全装进一个袋子拎着，这是 bfloat16。单件东西没那么好照顾了，但一趟能拎两倍。

混合精度就是：重活用袋子拎，碰到要小心的东西再拿出来单独拿。

## 用在哪里

混合精度包在模型的前向传播外面。注意力层和前馈层里的每次矩阵乘法都用 bfloat16 算，loss 用 float32 算，权重更新保存在 float32 里。

```python
with torch.amp.autocast('cuda', enabled=True):
    # 这里面的运算都用 bfloat16
    logits, loss = model(input_ids, target_ids)

# loss 是 float32，保证反向传播准确
loss.backward()
```

> 📌 **中文版注：** 这里有个容易踩的坑：`torch.amp.autocast('cuda')` 不写 `dtype` 时，默认用的是 **float16**，不是 bfloat16。要用 bfloat16 必须显式写 `torch.amp.autocast('cuda', dtype=torch.bfloat16)`。本仓库 `main.py` 的训练循环里就没写 dtype，所以在 NVIDIA 显卡上实际跑的是 float16，这也正是它需要配一个 `GradScaler` 的原因（见下文）。

不用混合精度，训练一个大语言模型要多花一倍时间、多占一倍显存。用了它，同样的硬件能训更大的模型。

## 为什么需要它

神经网络训练的瓶颈是矩阵乘法。注意力层要算 Q 乘 K 的转置，前馈层要算输入乘权重矩阵，这些运算占了训练时间的大头。能让它们快一倍，训练时间就砍掉一半。

数字格式越小，矩阵乘法越快，因为每个数占的内存更少。float32 每个数 4 字节，bfloat16 每个数 2 字节，同样的内存能装两倍的数，GPU 一次能处理更宽的一批，结果大约快一倍。

那为什么不全用 float16，速度还能更快？问题出在范围上。float16 最大只能表示到六万五千左右，训练中的中间值可能超过这个上限，一旦溢出就变成无穷大，模型输出全是垃圾。早期的半精度训练失败，就是因为这个。

bfloat16 的解法是保持和 float32 一样的范围，两者能表示的最大值都约为 3.4 × 10³⁸。bfloat16 不会溢出，只是在这个范围内精度低一些。对神经网络训练来说，这个取舍正合适：中间值需要大范围，但每个激活值用不着七位有效数字。

> 📌 **中文版注：** 「不会溢出」说得太绝对了。bfloat16 的上限和 float32 一样，超过 3.4 × 10³⁸ 照样变 inf，只是训练中几乎碰不到这么大的数，实际上可以当作不会溢出。

## 什么时候发明的

bfloat16 是 Google 在 2017 年左右为自家 TPU 设计的（b 就是 Google Brain 的 Brain），从一开始就是为神经网络训练量身定做的。NVIDIA 在 2020 年的 A100 上开始支持它。现在主流 GPU 都原生支持 bfloat16，用 bfloat16 做混合精度训练已经是线上语言模型训练的默认做法。

> 📌 **中文版注：** 「主流 GPU 都支持」要打个折扣。只有计算能力 8.0 及以上（Ampere 架构起，比如 A100、A10、RTX 30/40 系列）才原生支持 bfloat16。很多人在用的 RTX 20 系列、V100，以及 Colab 和 Kaggle 免费的 T4 都不支持，这些卡上只能用 float16 + GradScaler。本仓库[国内免费 GPU 一键运行](../notebooks/modelscope_train_zh.ipynb)用的魔搭免费实例，分配到的卡型以页面显示为准，可以用下面的代码自己查。

## 三种数字格式对比

```
Float32:    32 bits total
            1 bit for sign
            8 bits for exponent (range)
            23 bits for mantissa (precision)
            Range: up to ±3.4 × 10³⁸
            Precision: 7 decimal digits

Bfloat16:   16 bits total
            1 bit for sign
            8 bits for exponent (range)
            7 bits for mantissa (precision)
            Range: up to ±3.4 × 10³⁸ (same as float32!)
            Precision: 2 decimal digits

Float16:    16 bits total
            1 bit for sign
            5 bits for exponent (range)
            10 bits for mantissa (precision)
            Range: up to ±65504 (can overflow!)
            Precision: 3 decimal digits
```

| 格式 | 总位数 | 符号位 | 指数位（管范围） | 尾数位（管精度） | 范围 | 精度 |
|---|---|---|---|---|---|---|
| float32 | 32 | 1 | 8 | 23 | ±3.4 × 10³⁸ | 约 7 位有效数字 |
| bfloat16 | 16 | 1 | 8 | 7 | ±3.4 × 10³⁸（和 float32 一样） | 约 2 位 |
| float16 | 16 | 1 | 5 | 10 | ±65504（会溢出） | 约 3 位 |

注意 bfloat16 和 float32 范围一样，区别只在精度：bfloat16 尾数 7 位，float32 有 23 位。所以 bfloat16 大约只有两位有效数字，float32 有七位。对神经网络训练来说两位够用，梯度和激活值不需要极高的精度，量级对就行。

float16 精度比 bfloat16 高，但范围很差，长时间训练时容易溢出，bfloat16 不会。这就是 bfloat16 胜出的原因。

> 📌 **中文版注：** 一个直观的例子：在 bfloat16 里，`1 + 0.001` 的结果还是 `1`，因为 7 位尾数分辨不出这么小的差别。这就是为什么权重本身要存在 float32 里（见第 3 部分），否则学习率乘出来的小更新会被直接「吞掉」。可以自己试：`(torch.tensor(1.0, dtype=torch.bfloat16) + 0.001).item()`。

## 实际怎么运作

训练循环分三部分，每部分用不同的精度策略。

### 第 1 部分：前向传播

大部分运算在 autocast 上下文里用 bfloat16 跑。

```python
with torch.amp.autocast('cuda', enabled=True):
    logits, loss = model(input_ids, target_ids)
```

autocast 上下文管理器会在安全的地方自动把运算转成 bfloat16。矩阵乘法和卷积会被转换；RMSNorm 这类归一化运算因为需要更高精度，会留在 float32。开发者不用手动指定哪些运算要转换，autocast 会处理。

> 📌 **中文版注：** 再提醒一次，这段代码按原样写，跑的是 float16。另外 autocast 的自动规则是按 PyTorch 内置算子定的：`layer_norm`、`softmax`、`cross_entropy` 这类会自动升到 float32，但本仓库手写的 RMSNorm（`x.pow(2).mean(...)` 这种写法）是由一个个基础算子拼起来的，不一定会被识别成「归一化」。稳妥的写法是在 RMSNorm 里先 `x.float()` 算完再转回原类型，LLaMA 的官方实现就是这么做的。

### 第 2 部分：反向传播

loss 是 float32，保证准确。反向传播算梯度，有的梯度是 float32，有的是 bfloat16。一个梯度缩放器（gradient scaler）负责防止下溢。

梯度缩放器在反向传播前把 loss 乘一个很大的数，把很小的梯度推进 bfloat16 能表示的范围；反向传播结束后，再在更新权重前把梯度除回去。这样极小的梯度就不会在 bfloat16 里变成 0。

```python
scaler = torch.amp.GradScaler('cuda', enabled=True)
scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

> 📌 **中文版注：** 这一段把 float16 和 bfloat16 搞混了。梯度缩放是为 **float16** 准备的：float16 的指数只有 5 位，小于约 6 × 10⁻⁸ 的梯度会直接变成 0（下溢）。bfloat16 的指数位和 float32 一样多，下溢范围也一样，**用 bfloat16 时不需要 GradScaler**，PyTorch 官方文档也是这么建议的。本仓库 `main.py` 配了 GradScaler 是对的，因为它实际跑的是 float16（见上面的中文版注）。

### 第 3 部分：更新权重

主权重（master weights）始终存成 float32。反向传播之后，梯度作用到 float32 的权重上。这样即使前向用 bfloat16 计算，权重本身在多次更新里也不会丢精度。之所以叫「混合」精度，就是因为前向用半精度、权重存储用全精度。

```python
# 主权重始终是 float32
optimizer.step()  # 把 float32 梯度作用到 float32 权重上
```

## 一个小代码示例

```python
import torch

# 检查你的 GPU 是否支持 bfloat16
if torch.cuda.is_available():
    capability = torch.cuda.get_device_capability()
    print(f"GPU compute capability: {capability}")
    bf16_ok = capability[0] >= 8
    print(f"Bfloat16 supported: {bf16_ok}")
else:
    print("No GPU available. Mixed precision requires CUDA.")
    print("CPU training runs in float32 only.")

# 简单的速度对比
if torch.cuda.is_available():
    size = 4096
    a = torch.randn(size, size, device='cuda')
    b = torch.randn(size, size, device='cuda')

    # Float32
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()
    c32 = a @ b
    end.record()
    torch.cuda.synchronize()
    t32 = start.elapsed_time(end)

    # Bfloat16
    start.record()
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        c16 = a @ b
    end.record()
    torch.cuda.synchronize()
    t16 = start.elapsed_time(end)

    print(f"\nMatrix multiply {size}x{size}:")
    print(f"Float32 time:  {t32:.1f} ms")
    print(f"Bfloat16 time: {t16:.1f} ms")
    print(f"Speedup:       {t32/t16:.1f}x")
```

> 📌 **中文版注：** 这段计时有两个问题，结果可能很离谱：一是第一次矩阵乘法要初始化 cuBLAS，float32 那次会被算进启动开销；二是 bfloat16 那次的计时里包含了把 a、b 转成 bfloat16 的时间。想测准一点，先各跑几次热身，再把 `a.bfloat16()`、`b.bfloat16()` 提前转好，循环跑 10 次取平均。另外 A100 等 Ampere 卡上 PyTorch 可能对 float32 矩阵乘法启用 TF32，float32 本身也会被加速，差距会比「两倍」小或大，以实测为准。

## 什么时候不该用

有些运算降低精度后会变差。RMSNorm 这类归一化层应该留在 float32；注意力里的 softmax 为了数值稳定应该用 float32；loss 必须用 float32 算，梯度才准。这些大部分 autocast 会自动处理。

在 CPU 上训练，混合精度没有好处。CPU 没有原生的 bfloat16 支持，来回转换只会增加开销、不会提速。我们的代码会检查 CUDA 是否可用，只在 GPU 上开启混合精度。

> 📌 **中文版注：** 这里有两点要补充。一是较新的 Intel 至强（支持 AVX512-BF16 或 AMX）其实有原生 bfloat16，PyTorch 也提供 `torch.amp.autocast('cpu', dtype=torch.bfloat16)`，但普通家用 CPU 基本用不上，结论对大多数人成立。二是 `main.py` 的判断条件是 `device.type != 'cpu'`，所以在 Mac 的 MPS 上也会打开 autocast，不只是 CUDA。

## 需要记住的

混合精度训练让大部分运算用 bfloat16 提速，关键数值留在 float32 保证精度。bfloat16 的范围和 float32 一样，实际训练中不会溢出；它精度较低，但神经网络不需要每个数都有七位有效数字。

结果是速度大约翻倍、显存大约减半，模型质量看不出损失。线上的语言模型都是用混合精度训的，它不是可选的优化，而是标准训练方式。

> 📌 **中文版注：** 显存「减半」主要指激活值。按[速查表](cheatsheet.md)中文版注里的算法，混合精度下权重、梯度、优化器状态加起来每个参数仍要 16 字节左右，省下来的主要是前向过程中存下的中间激活值。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
