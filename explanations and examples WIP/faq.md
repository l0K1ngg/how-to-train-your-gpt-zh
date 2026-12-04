# 常见问题与排错

> 📌 **中文版注：** 本页末尾新增了一节「国内环境常见问题」，下载慢、连不上、中文显示成方框这类问题先看那里。

## 训练

### 问：训练了几千步，loss 一直卡在 10.8，哪里出错了？

10.8 是随机模型在整个词表上均匀猜测时的 loss，等于 ln(50257)。loss 一直停在 10.8，说明模型没在学。可能的原因有这几个。

学习率太低，推不动权重。临时把 3e-4 调到 1e-3，看 loss 动不动。

优化器没有在更新。检查是否调用了 `optimizer.step()`，以及之后有没有调用 `optimizer.zero_grad()`。

梯度是 0。可能是 loss 计算或反向传播有 bug。检查是否调用了 `loss.backward()`、梯度是否在流动：反向传播后打印 `model.layers[0].attention.qkv_proj.weight.grad`，它应该不为 0。

数据有问题。可能输入和目标完全一样，或者目标全是同一个 token。打印几条样本看看。

> 📌 **中文版注：** 10.8 这个数只对 GPT-2 的 5 万词表成立。用中文版新增章节里 8000 词表的中文分词器，随机水平是 ln(8000) ≈ 8.99，卡在 9 左右才是同一种情况。

### 问：loss 变成 NaN 了，怎么回事？

NaN 的意思是「不是一个数」（Not a Number），说明某个数溢出了或者除了 0。几乎总是因为学习率太高，或者没加梯度裁剪。

解决办法：学习率降到十分之一；加上 max_norm 为 1.0 的梯度裁剪；检查 loss 函数算得对不对。在算 loss 之前打印 logits：如果 logits 里已经有 NaN，问题出在模型的前向传播；如果 logits 正常，问题出在 loss 计算。

### 问：loss 降了一阵，然后突然飙升

这是梯度爆炸。某个少见的批次产生了非常大的梯度，把模型权重一下子甩到了 loss 很高的区域。

解决办法：加梯度裁剪。`torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`，要放在 `loss.backward()` 之后、`optimizer.step()` 之前。

> 📌 **中文版注：** 用了 float16 混合精度（本仓库在 N 卡上默认就是）时，裁剪之前还要先 `scaler.unscale_(optimizer)`，否则裁剪的是放大过的梯度，阈值就不对了。详见 [梯度裁剪专题](gradient_clipping.md)。

### 问：CPU 上训练太慢了，怎么办？

CPU 训练比 GPU 慢 10 到 50 倍。可以这样：

用 tiny 配置（d_model=256，4 层），CPU 上几分钟就能训完。small 配置（d_model=768，12 层）要好几天。

用梯度累积，在不多占内存的情况下模拟更大的批。但这不会提速，只是让你能用更大的等效批大小。

用云端 GPU。Google Colab 提供免费的 T4 GPU，运行 Colab 笔记本就能一键训练。

> 📌 **中文版注：** 国内用 Colab 需要科学上网。可以用中文版新增的 [魔搭免费 GPU 版笔记本](../notebooks/modelscope_train_zh.ipynb)，打开就能跑，训练的还是中文模型。

有 Mac 的话用 Apple MPS。main.py 现在会自动检测 MPS 并开启混合精度。

### 问：一定要训满 5 万步吗？

不用，可以提前停。tiny 配置训 500 步，loss 大约在 6 到 7。模型不会好，但能证明代码没问题。small 配置训 5000 步，能明显看出在学。5 万步是为了达到可用的质量。生成的文本让你满意了，随时可以停。

### 问：怎么知道模型是不是过拟合了？

如果训练 loss 一直在降，但模型生成的文本重复或者不知所云，那就是过拟合了：模型把训练数据背了下来，而不是学到了通用的规律。

解决办法：调高 dropout（试试 0.2 或 0.3）；调高权重衰减（试试 0.2）；减少训练步数；用更大、更多样的数据集。

> 📌 **中文版注：** 判断过拟合更可靠的办法是留一份**验证集**：从数据里拿出一小部分不参与训练，定期算它的 loss。训练 loss 还在降、验证 loss 却开始回升，就是过拟合。生成的文本重复更常见的原因是采样设置（见下面的生成部分），不一定是过拟合。本仓库的 `main.py` 没有划验证集，想加的话，像 `chinese/train_chinese.py` 那样留出最后 2% 的文本就行。

## 生成

### 问：模型生成的全是乱码

对随机初始化、或者只训了很少几步的模型来说，这很正常。tiny 配置训 500 步，输出基本也还是乱码，模型要训几千步才能写出通顺的文本。

如果模型训了很多步还在出乱码，检查生成时用的分词器和训练时是不是同一个。生成和训练用的分词器不同，token 编号代表的东西就不一样，输出必然是垃圾。

> 📌 **中文版注：** 用中文分词器训练的模型，加载时一定要配同一个 `tokenizer_zh_8000.json`。`train_chinese.py` 保存检查点时把分词器路径也一起存进去了，就是为了防这个错。

### 问：模型一遍遍重复同一句话

这是一个常见问题，叫重复退化（repetitive degeneration）。模型学到「重复自己」是一个保险的预测，因为文本里本来就常有重复的模式。

解决办法：把温度调到 0.8 或 1.0；用 k=50 的 top-k 采样；用 p=0.9 的 top-p 采样。这些办法能防止模型总是挑最可能的那个 token，而那个 token 往往就是重复。

### 问：怎么让模型更有创意？

温度调到 1.2 或 1.5；去掉 top_k，或者调大到 100；top_p 设成 0.95。模型会更多地挑不那么可能的 token，输出更多样。

### 问：怎么让模型更符合事实？

温度降到 0.3 或 0.5；top_k 设成 20；top_p 用 0.5 到 0.7。模型会只挑它最有把握的预测，更准确，但没那么有趣。

> 📌 **中文版注：** 这三个参数的原理和国产模型的官方推荐值，见 [采样参数专题](sampling.md)。另外要注意，「降温度」只能让模型说它最有把握的话，没法让一个小模型凭空知道它没学过的事实。

### 问：输出里的 `<|endoftext|>` 是什么？

这是文本结束标记。训练时模型在文档之间都放了这个 token。生成时模型有时会预测出它，意思是模型觉得文本该结束了。可以把它过滤掉，或者一出现就停止生成。

## 架构

### 问：为什么用 RoPE，而不是可学习的位置嵌入？

可学习的位置嵌入处理不了比训练长度更长的序列：用 1024 个 token 训练，模型就处理不了 2048 个。RoPE 捕捉的是相对位置，所以能推广到任意长度。RoPE 也没有需要学习的参数，等于白捡的改进。

> 📌 **中文版注：** 「推广到任意长度」说得太满了。RoPE 直接用在比训练长得多的序列上，效果同样会明显下降，实际要靠 NTK 缩放、YaRN 这类方法才能扩展上下文。详见 [RoPE 专题](rope.md)。

### 问：为什么用 RMSNorm，而不是 LayerNorm？

RMSNorm 数学上更简单，大约快 15%。它去掉了减均值和偏置，实验表明这两步没必要。现代模型都用 RMSNorm。

### 问：为什么用 SwiGLU，而不是 ReLU 或 GELU？

SwiGLU 有门控机制，能学会哪些信息放行、哪些拦下。ReLU 和 GELU 对每个输入一视同仁。门控让 SwiGLU 每个参数的表达能力更强，模型大了以后就体现为更好的效果。

### 问：为什么要权重共享？

嵌入层和输出层做的是互逆的事：嵌入把 token 编号映射成向量，输出层把向量映射成 token 概率。共用一个矩阵能省下 30% 的参数，而且训练效果更好，因为每个 token 的嵌入会从两个方向都收到梯度信号。

> 📌 **中文版注：** 省多少取决于词表占比，30% 只是个大概。大模型普遍不共享，详见 [权重共享专题](weight_tying.md)。

### 问：我们的模型用了 Flash Attention 吗？

没有。Flash Attention 是一个优化过的 CUDA 内核，能把注意力提速 2 到 4 倍，数学上不变。我们的实现用的是标准 PyTorch 操作，慢一些，但容易看懂。真正上线时可以换成 Flash Attention。

> 📌 **中文版注：** 想低成本试一下，可以把注意力里手写的 softmax 那几行换成 PyTorch 自带的 `F.scaled_dot_product_attention(q, k, v, is_causal=True)`，在支持的显卡上会自动调用 Flash Attention 这类高效实现。

### 问：我们的模型用了分组查询注意力吗？

没有。分组查询注意力（GQA）让键和值的头数比查询的头数少，能省下推理时 KV 缓存的内存。我们的模型用的是标准多头注意力，Q、K、V 的头数一样。

## 硬件

### 问：能在笔记本电脑上训练吗？

能。tiny 配置（256 维、4 层、1700 万参数）在现代笔记本 CPU 上 2 到 5 分钟就能训完。small 配置（768 维、12 层、1.52 亿参数）在 CPU 上要几小时到几天。有 GPU 差别巨大。

### 问：需要什么显卡？

tiny 配置：任何 GPU 或 CPU 都行。
GPT-2 Small（152M）：最少 4GB 显存，8GB 比较宽裕。
GPT-2 Medium（350M）：最少 8GB 显存，12GB 比较宽裕。
GPT-3 1.3B：最少 12GB 显存，16GB 比较宽裕。
GPT-3 6.7B：最少 24GB 显存。
GPT-3 175B：8 块 A100 80GB。

> 📌 **中文版注：** 1.3B 和 6.7B 这两行只适用于推理或 LoRA/QLoRA 微调，不适用于从零完整训练。按每个参数约 16 字节估算（见 [速查表](cheatsheet.md) 的中文版注），1.3B 完整训练光权重、梯度和优化器状态就要 20GB 以上，6.7B 要 100GB 以上。同理，175B 用 8 块 A100 也只够推理，训练要上千块。

### 问：我的模型占多少内存？

经验法则：训练时，每个参数权重占 2 字节（bfloat16），优化器状态再占 8 字节（float32），合计每个参数约 10 字节。

```
17M params:  170 MB training memory
152M params: 1.5 GB training memory
7B params:   70 GB training memory (needs multiple GPUs)
```

（1700 万参数约 170MB；1.52 亿参数约 1.5GB；70 亿参数约 70GB，需要多块 GPU。）

> 📌 **中文版注：** 这里漏算了梯度（每参数 4 字节）和激活值，实际要比表里多。

## Bug

### 问：PyTorch 2.6 以上加载检查点失败

PyTorch 2.6 把 `torch.load` 的默认值改成了 `weights_only=True`。加载包含 GPTConfig 这类自定义类的检查点时，要传 `weights_only=False`。我们的代码已经处理了。如果你用的旧笔记本没改，自己在 load 调用里加上 `weights_only=False`。

> 📌 **中文版注：** `weights_only=False` 会允许检查点里的任意 Python 对象被执行，只对自己训练、可信来源的检查点这么用，别人发来的 `.pt` 文件不要这样加载。

### 问：注意力里报形状不匹配

最常见的原因是序列长度和头数的位置弄反了。我们的注意力期望输入是 [batch, seq_len, d_model]，内部再变形成 [batch, num_heads, seq_len, head_dim]。如果你的输入在 seq_len 的位置放了 num_heads，广播就会失败。

### 问：loss 打印出来是 0.0000

loss 可能被算成了 0 除以某个数。检查 logits 和 targets 的形状对不对，cross_entropy 调用得对不对。交叉熵要求 logits 的形状是 [N, vocab_size]，targets 的形状是 [N]，里面是整数类别编号。

### 问：报错 `RuntimeError: expected scalar type Float but found Half`

开了混合精度，但某个操作要的是 float32，就会出这个错。前向传播用 `torch.amp.autocast(device_type, enabled=True)` 包起来，loss 计算保持 float32。autocast 上下文管理器会替大多数操作处理好类型转换。

> 📌 **中文版注：** 报错里出现 Half，说明跑的是 float16。这类错误多半出在 autocast 外面手动做的运算（比如在 autocast 里得到的 float16 张量，拿出来和 float32 张量做矩阵乘法），在那一步把两边统一成 `.float()` 即可。原因详见 [混合精度专题](mixed_precision.md)。

### 问：训练几步后注意力权重全变成 NaN

通常是 softmax 之前的注意力分数太大了。检查算注意力分数时有没有除以 `sqrt(head_dim)`。不除的话，分数可能大到让 `exp(score)` 溢出成无穷大。

### 问：import tiktoken 报错

安装 tiktoken：`pip install tiktoken`。这是 GPT-2 和 GPT-3 用的分词器，用 Rust 写的，非常快。安装时如果报编译错误，试试 `pip install tiktoken --no-binary tiktoken`，或者升级 pip。

> 📌 **中文版注：** `--no-binary` 的意思是「强制从源码编译」，会让编译错误更容易出现，方向反了。报编译错误时应该先 `python -m pip install -U pip` 升级 pip，让它能下载预编译好的安装包；还不行就装好 Rust 工具链再试。

## 中文版新增：国内环境常见问题

### 问：pip 安装很慢或者超时

换国内镜像，比如清华源：`pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple`。注意 CUDA 版的 PyTorch 仍然建议按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 给出的命令安装，镜像里的通常是 CPU 版。

### 问：`load_dataset` 或 `from_pretrained` 连不上 huggingface.co

设置环境变量走镜像：Linux/Mac 用 `export HF_ENDPOINT=https://hf-mirror.com`，Windows PowerShell 用 `$env:HF_ENDPOINT="https://hf-mirror.com"`。在 Python 里设的话，要放在 `import datasets` 之前。`chinese/train_chinese.py` 已经默认这样设好了。

### 问：tiktoken 第一次运行卡住或报网络错误

`tiktoken.get_encoding("gpt2")` 第一次要从 OpenAI 的服务器下载词表文件，国内可能超时。可以在能访问的环境下先运行一次，把缓存目录拷过来，并用环境变量 `TIKTOKEN_CACHE_DIR` 指向它。或者直接用中文版新增章节里自己训练的中文分词器，完全不需要 tiktoken 联网。

### 问：matplotlib 画图时中文显示成方框

matplotlib 默认字体里没有中文。画图前加两行：

```python
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei']  # Mac 用 'PingFang SC'，Linux 用 'WenQuanYi Zen Hei'
plt.rcParams['axes.unicode_minus'] = False             # 负号正常显示
```

### 问：我想让模型说中文

本仓库原版是在英文维基上用 GPT-2 分词器训练的，只会说英文。中文版新增了一章 [用中文训练你的 GPT](../chinese/README.md)：先在中文维基上训练一个中文分词器，再用和 `main.py` 完全相同的模型结构训练，CPU 也能跑。

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
