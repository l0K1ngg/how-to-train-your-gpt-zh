# QLoRA：量化版 LoRA

## 简短回答

QLoRA 就是 LoRA 加量化。先把基座模型压缩到每个权重 4 bit，再套上 LoRA 适配器。和全精度模型相比，显存能省到四分之一到八分之一。一个 70 亿参数的模型平时要 14 GB，现在不到 4 GB 就能跑，笔记本上也能微调了。

## 量化发生在哪里

只有冻结的基座模型被量化，LoRA 适配器矩阵保持全精度。训练时，4 bit 权重会临时反量化回 16 bit 参与前向和反向计算。反量化发生在计算内部，你看不到。模型以 4 bit 存储，以 16 bit 计算。

```
基座模型权重（冻结）：
  以 4 bit 整数存储
  计算时反量化成 bfloat16
  计算完再量化回去（梯度不流经它们）

LoRA 适配器（训练）：
  以 bfloat16 存储和计算
  梯度正常流经它们
```

> 📌 **中文版注**：更准确地说，反量化出来的 16 bit 权重只是计算时的临时副本，用完就丢，存着的 4 bit 权重从头到尾没变过，并不存在"再量化回去"这一步。

## 为什么是 4 bit

标准的 float32 每个权重用 32 bit，bfloat16 用 16 bit，4 bit 量化只用 4 bit。位数越少，显存占用越小，从显存里读权重的时间也越短。

```
Float32 模型（70 亿参数）：    28 GB  （7B × 4 字节）
Bfloat16 模型（70 亿参数）：   14 GB  （7B × 2 字节）
4 bit 量化（70 亿参数）：       3.5 GB （7B × 0.5 字节）
再加 LoRA 适配器：             约 0.1 GB（可忽略）
```

省下的显存非常可观。一个用 bfloat16 在 24 GB 的 RTX 3090 上放不下的模型，换成 4 bit 轻松放下，还能剩出空间给训练批次。

## 量化怎么做

量化是把浮点数映射到一小组整数上。最简单的量化就是四舍五入到最近的整数。但神经网络里的权重分布并不均匀，有的层权重扎堆在零附近，有的层分布范围很宽。

QLoRA 用一种叫 NormalFloat4（NF4）的技术。它假设权重服从正态分布，在大多数权重所在的零附近多放几个量化档位，在权重很少的两端少放几个。

```
普通均匀量化（以 2 bit 为例）：
  0.00 ... 0.25 ... 0.50 ... 0.75 ... 1.00
  每个区间一样宽。

NormalFloat 量化（以 2 bit 为例）：
  0.00 ......... 0.10 . 0.40 ......... 1.00
  零附近区间多，两端区间少。
```

结果是同样位数下量化误差更小。大多数权重在零附近，得到的精度高；两端少数离群权重精度低一些。这正好符合预训练模型权重的实际分布。

## 一个小代码例子

下面是 QLoRA 训练时量化和反量化权重的简化版本。

```python
import torch

def quantize_4bit(weights, block_size=64):
    """
    把权重矩阵量化到 4 bit。
    按块处理，精度更好。
    """
    out_features, in_features = weights.shape
    quantized = torch.zeros(out_features, in_features // 2, dtype=torch.uint8)

    for i in range(0, out_features):
        for j_start in range(0, in_features, block_size):
            j_end = min(j_start + block_size, in_features)
            block = weights[i, j_start:j_end]

            # 找出这一块的最小值和最大值
            w_min = block.min()
            w_max = block.max()

            # 量化到 4 bit（16 个档位）
            scale = (w_max - w_min) / 15.0
            zero_point = -w_min / scale

            quantized_block = torch.clamp(
                torch.round(block / scale + zero_point), 0, 15
            ).to(torch.uint8)

            # 把两个 4 bit 值塞进一个 8 bit 字节
            for j in range(0, len(quantized_block), 2):
                byte_idx = j_start // 2 + j // 2
                high = quantized_block[j] << 4
                low = quantized_block[j + 1] if j + 1 < len(quantized_block) else 0
                quantized[i, byte_idx] = high | low

    return quantized


def dequantize_4bit(quantized, original_shape, block_size=64):
    """
    从 4 bit 量化权重还原出近似的浮点值。
    这个简化版没有保存每块的缩放系数。
    真正的 QLoRA 会把缩放系数和零点一起存下来。
    """
    out_features, packed_in_features = quantized.shape
    in_features = packed_in_features * 2
    reconstructed = torch.zeros(out_features, min(in_features, original_shape[1]))

    for i in range(out_features):
        for j in range(0, min(in_features, original_shape[1]), 2):
            byte_idx = j // 2
            packed = quantized[i, byte_idx].item()
            high = (packed >> 4) & 0xF
            low = packed & 0xF
            if j < original_shape[1]:
                reconstructed[i, j] = float(high)
            if j + 1 < original_shape[1]:
                reconstructed[i, j + 1] = float(low)

    return reconstructed


# 示例：量化再反量化一个小权重矩阵
weights = torch.randn(4, 16) * 0.5
quantized = quantize_4bit(weights, block_size=8)
reconstructed = dequantize_4bit(quantized, weights.shape, block_size=8)

# 真正的 QLoRA 会保存每块的缩放系数和偏移量，
# 所以还原出来的值会和原值接近得多
print(f"Original shape: {weights.shape}")
print(f"Quantized shape: {quantized.shape}")
print(f"Compression ratio: {weights.numel() * 4 / quantized.numel():.1f}x")
```

真正的 QLoRA 实现会给每一块单独存缩放系数和零点。反量化时，整数值用各自块的缩放系数和零点换算回去。这比上面这个丢掉了每块元数据的简化版精确得多。

> 📌 **中文版注**：这段示例代码为了好懂做了简化，用的是普通的最小值-最大值均匀量化，不是 NF4；反量化也只输出 0~15 的整数档位，没有换算回原值。它只用来演示"打包两个 4 bit 进一个字节"的思路。

## 双重量化

QLoRA 还会对量化常数本身再量化一轮。每块权重都有一个缩放系数，负责在整数表示和浮点表示之间换算。这些缩放系数默认按 float32 存，双重量化把它们压到 8 bit。

双重量化省下的不多，平均每个参数约 0.13 bit。但对 70 亿参数的模型来说大约是 120 MB，在显存很紧的显卡上塞模型时还是有用的。

> 📌 **中文版注**：按 QLoRA 论文，量化常数的开销从每参数约 0.5 bit 降到约 0.127 bit，省下的是约 0.37 bit（0.127 是剩下的开销，不是省下的量）。按这个算，70 亿参数模型大约省 300 多 MB。

## 分页优化器

QLoRA 训练用的优化器会像操作系统管理内存一样管理显存。显存不够时，优化器把一部分优化器状态换页到 CPU 内存；需要时再换回显存。

这能避免训练时爆显存。没有分页的话，一次大的梯度计算带来的显存尖峰就可能让训练崩掉。有了分页，优化器在 GPU 和 CPU 之间倒腾数据，扛过这个尖峰。

这招借鉴自操作系统：虚拟内存把页面换到磁盘上，让进程能用比物理内存更多的内存。这里是把同样的思路用在训练时的显存管理上。

## 取舍

QLoRA 比 LoRA 稍慢，因为要反量化。每次前向和反向都要把基座权重从 4 bit 转成 16 bit，增加了计算时间。但省下的显存通常比慢下来的那点时间更重要。一个用 bfloat16 根本训不了的模型，用 QLoRA 就能训成。

效果比 LoRA 略差一点。量化会引入噪声，转成 4 bit 时会丢一些信息，但损失很小。在常见基准上，大多数任务 QLoRA 和 LoRA 只差几个百分点以内。

## 什么显卡能跑什么

```
16 GB 显卡（RTX 4080 笔记本）：
  LoRA：最多微调约 7B 的模型
  QLoRA：最多微调约 13B 的模型

24 GB 显卡（RTX 3090/4090）：
  LoRA：最多微调约 13B 的模型
  QLoRA：最多微调约 34B 的模型

12 GB 显卡（RTX 3060/4060）：
  LoRA：最多微调约 3B 的模型
  QLoRA：最多微调约 7B 的模型

8 GB 显卡（RTX 2070）：
  LoRA：最多微调约 1B 的模型
  QLoRA：最多微调约 3B 的模型
```

> 📌 **中文版注**：这些是粗略的经验值，实际能跑多大还取决于序列长度、批大小，以及是否开梯度检查点。比如 13B 模型用 bfloat16 光权重就要约 26 GB，24 GB 的卡上做 LoRA 一般还得配合 8 bit 加载之类的手段。

## 一段真实的 QLoRA 训练代码

用的是实现了 QLoRA 的流行库 bitsandbytes。

```python
import torch
from transformers import AutoModelForCausalLM, BitsAndBytesConfig

# 配置 4 bit 量化
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",            # NormalFloat4
    bnb_4bit_compute_dtype=torch.bfloat16, # 用 bfloat16 计算
    bnb_4bit_use_double_quant=True,        # 开启双重量化
)

# 以 4 bit 加载一个 7B 模型（约 4 GB，而不是约 14 GB）
model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-2-7b-hf",
    quantization_config=bnb_config,
    device_map="auto",
)

# 在上面加 LoRA（用 peft 库）
from peft import LoraConfig, get_peft_model

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 输出：trainable params: 8,388,608 || all params: 6,746,726,400 || trainable%: 0.12%

# 接下来照常训练，只有 LoRA 参数会更新。
# 4 bit 的基座模型保持冻结。
```

> 📌 **中文版注：**`meta-llama/Llama-2-7b-hf` 是需要在 Hugging Face 上申请授权的模型，国内下载还得配镜像（见第 1 章的 `HF_ENDPOINT`）。只想跑通流程的话，可以换成不需要申请的模型，比如 `Qwen/Qwen2.5-7B`，它的注意力投影层也叫 `q_proj`、`v_proj`，其余代码不用改。另外 bitsandbytes 早期版本不支持 Windows，新版本已经支持，装最新版即可。

## 要记住的

QLoRA 把冻结的基座模型压到 4 bit，LoRA 适配器保持全精度。两者结合，就能微调原本塞不进显存的模型。同样的位数下，NF4 量化比均匀量化更准。双重量化从量化常数里再挤出一点显存。分页优化器防止爆显存。QLoRA 是在消费级硬件上微调的标准做法。

---

**上一篇：**[LoRA 详解](02_lora_explained.md)
**下一篇：**[数据准备](04_data_preparation.md)

---

<sub>本文译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
