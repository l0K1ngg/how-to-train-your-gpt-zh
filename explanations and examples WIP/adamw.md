# AdamW：训练语言模型的优化器

## 是什么

AdamW 是训练时负责更新模型权重的算法。算出预测错了多少、每个权重该往哪个方向挪之后，由 AdamW 决定具体挪多远。它会根据每个参数过去的梯度历史，聪明地做这个决定。

可以想成在大雾里下山。你看不见山脚，只能用脚感觉哪边是下坡，走一步，再感觉一下。笨办法是每步都迈一样大，但山有的地方陡、该迈大步，有的地方平、该迈小步。AdamW 记得每个参数那里的坡有多陡，据此调整步子大小；它还记得大致的方向，保持往前的惯性。

AdamW 里的 W 指的是"解耦的权重衰减"（decoupled weight decay），这是它相对原版 Adam 的关键改进。权重衰减会慢慢把所有权重往 0 拉，防止它们长得太大。AdamW 把这一拉和梯度计算分开做，分开之后权重衰减才真正起作用。

## 用在哪里

每一步训练，在反向传播之后调用 AdamW。它拿到已经算好、裁剪过的梯度，更新到模型权重上。

```python
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()  # AdamW 在这里更新权重
optimizer.zero_grad()
```

## 为什么不用普通的梯度下降

普通梯度下降很简单：每个权重朝着让损失变小的方向挪，所有权重的步长都一样。

```
weight = weight - learning_rate × gradient
```

这有三个问题。

第一，步长是固定的。需要大改的权重和只需微调的权重迈一样大的步子。学习率只能照顾最敏感的那些权重来定，结果其他权重都训得很慢。

第二，没有动量。如果梯度很吵，每一步都指向不同方向，优化器就会来回打之字，进展缓慢。动量把前几步的方向也考虑进来，抹平噪声。

第三，没有权重衰减。没有正则化，权重可以无限变大。权重大意味着模型对某些模式过度自信、忽略其他模式，也就是过拟合。

AdamW 把这三个问题都解决了。

## 什么时候发明的

Adam 由 Diederik Kingma 和 Jimmy Ba 在 2014 年发表，很快成了深度学习的默认优化器。但研究者注意到，Adam 里权重衰减的实现和自适应学习率搅在了一起，结果权重衰减并不能真正防止权重变大，主要只是拖慢了训练。

AdamW 由 Ilya Loshchilov 和 Frank Hutter 在 2017 年提出。他们证明，把权重衰减和自适应学习率解耦，问题就解决了。同样的超参数下，AdamW 的泛化比 Adam 更好。改动很简单，影响很大。GPT-3 用 AdamW 训练，LLaMA 也是，每个现代语言模型都用 AdamW。

## 怎么工作

AdamW 给每个参数维护两个滑动平均。第一个是动量，记录最近梯度的平均方向；第二个是"速度"，记录最近梯度的平均大小。

### 第 1 步：算出带噪声的梯度

```python
gradient = compute_gradient(loss, weight)
```

这是一批数据给出的原始信号，很吵，单独一批数据可能指错方向。

### 第 2 步：更新动量

```python
momentum = beta1 × momentum + (1 - beta1) × gradient
```

动量是过去梯度的加权平均。beta1 通常取 0.9，意思是旧的动量保留九成，新梯度只占一成，越早的梯度影响越小。动量抹平噪声，给出一个稳定的方向。

> 📌 **中文版注：**原文这里说"最近的梯度占九成"，说反了。按公式，新梯度的权重是 1 - beta1 = 0.1，历史累积占 0.9，这里已按公式改正。

### 第 3 步：更新速度

```python
velocity = beta2 × velocity + (1 - beta2) × gradient²
```

速度记录每个参数最近动得有多厉害。beta2 在训练大语言模型时通常取 0.95。一直大幅变动的参数速度高，一直不怎么动的参数速度低。

> 📌 **中文版注：**PyTorch 里 beta2 的默认值是 0.999。大语言模型普遍改成 0.95，因为它对最近的梯度反应更快，训练更稳。

### 第 4 步：偏差修正

动量和速度都从 0 开始，头几步会偏向 0。偏差修正就是来纠正这个的。

```python
momentum_corrected = momentum / (1 - beta1^t)
velocity_corrected = velocity / (1 - beta2^t)
```

t 是当前步数。走了很多步之后，这个修正几乎可以忽略；但在头几步，它防止优化器迈出没用的小碎步。

### 第 5 步：解耦的权重衰减

```python
weight = weight × (1 - learning_rate × weight_decay)
```

这一步把每个权重缩小一点点。权重衰减通常取 0.1，学习率 0.0003 时，每一步每个权重乘以 0.99997。几千步下来，权重被温和地推向 0。只有一直收到强梯度的权重能保持住，没用的权重会慢慢消失。

注意这一步在梯度更新之前，而且和梯度完全无关，这就是 AdamW 里"解耦"的意思。原版 Adam 把权重衰减混进了梯度缩放里，结果不起作用。

### 第 6 步：应用梯度

```python
weight = weight - learning_rate × momentum_corrected / (sqrt(velocity_corrected) + eps)
```

梯度这一步先乘以学习率，再除以速度的平方根。速度高的参数一直在大幅变化，就迈小步；速度低的参数一直很稳定，可以迈大步。eps 防止除以零。

## 两组参数

不是所有参数都该做权重衰减。偏置和归一化层的权重是一维的，负责调整激活值的偏移和缩放，把它们往 0 推会让它们没法干活。所以我们把参数分成两组，用不同的权重衰减值。

```python
def create_optimizer(model, config):
    decay_params = []      # 线性层和嵌入层的权重
    no_decay_params = []   # 偏置和归一化层的权重

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() <= 1 or 'norm' in name.lower() or 'bias' in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW([
        {'params': decay_params, 'weight_decay': 0.1},
        {'params': no_decay_params, 'weight_decay': 0.0},
    ], lr=3e-4, betas=(0.9, 0.95), eps=1e-8)
```

衰减组的权重衰减是 0.1，不衰减组是 0。优化器分别处理这两组。

## 超参数

每个优化器都有一些叫超参数的设置。AdamW 重要的几个：

```
learning_rate = 0.0003 (3e-4)
  每步迈多大。越小越稳，但越慢。

betas = (0.9, 0.95)
  多大程度相信过去的梯度。越大，更新越平滑。

weight_decay = 0.1
  把权重往 0 推得多狠。越大越不容易过拟合，但太大模型会"忘事"。

eps = 0.00000001 (1e-8)
  防止除以零的极小数，基本不用调。
```

这些是 LLaMA 的默认值，在 10 亿到 700 亿参数的模型上都久经考验。除非你在做很特别的事，一般没理由改。

> 📌 **中文版注：**LLaMA 论文里 eps 用的是 1e-5，学习率也随模型大小变化（7B 是 3e-4，65B 是 1.5e-4）。其余几项一致。

## 要记住的

AdamW 是训练语言模型的标准优化器。它把三样东西结合在一起：动量让训练稳，自适应学习率让训练快，解耦的权重衰减负责正则化。三者配合，训练又快又稳，还不容易过拟合。

正式训练语言模型都用 AdamW，超参数已经很成熟，很少需要调。和梯度裁剪一样，它没有明显的副作用，就是干这活的合适工具。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
