# 第 8 章：训练流程

## 「训练」到底是什么？

训练语言模型就像教小孩认字读书：

1. 给他看一句话：「小猫坐在___上」
2. 让他猜空着的那个词
3. 猜对了 → 很好，什么都不用改
4. 猜错了 → 纠正他，他稍微调整一下自己的理解
5. 用几百万个句子，重复几百万次

用数学的话说，这叫**梯度下降**：模型做出一个预测，量一下错得有多离谱（损失），然后把它那 1.24 亿个参数都稍微调一调，争取下次错得少一点。

## 训练循环：图解

```mermaid
flowchart TD
    A["📥 取一批文本<br/>'The cat sat on the mat'"] --> B["🔢 分词<br/>[464, 3797, 3332, 319, 262, 2603]"]
    B --> C["➡️ 前向计算<br/>模型预测：P(mat|The cat sat on the)"]
    C --> D["📉 算损失<br/>预测错得有多离谱？"]
    D --> E["⬅️ 反向计算（反向传播）<br/>算出：「每个权重该怎么改<br/>才能让损失变小？」"]
    E --> F["📈 更新权重（AdamW）<br/>把每个权重都往让损失变小的<br/>方向挪一点点"]
    style A fill:#1565c0,stroke:#0d47a1,color:#ffffff
    style D fill:#c62828,stroke:#b71c1c,color:#ffffff
    style F fill:#2e7d32,stroke:#1b5e20,color:#ffffff
```

## 交叉熵损失：数学

### 损失到底在衡量什么

假设模型对下一个词的预测是：

```
真正的下一个词："mat"（token ID 2603）

模型预测的概率：
  "mat"：  0.45  ← 模型觉得 45% 是 "mat"
  "rug"：  0.30  ← 30% 是 "rug"
  "floor"：0.15  ← 15%
  "table"：0.07  ← 7%
  "dog"：  0.03  ← 3% 是某个不相干的词
```

这次预测的**交叉熵损失**：
```
loss = -log(P("mat")) = -log(0.45) = 0.799
```

如果模型更有把握：
```
P("mat") = 0.95  →  loss = -log(0.95) = 0.051  ← 好多了！
```

如果模型错了，还错得很自信：
```
P("mat") = 0.01  →  loss = -log(0.01) = 4.605  ← 糟透了！
```

### 完整的交叉熵公式

对一次预测，正确类别是 `y`，预测概率是 `p`：
```
Loss = -log(p_y)
```

对一批 `N` 次预测：
```
Loss = -(1/N) Σ log(p_y_true)
```

`F.cross_entropy(logits, targets)` 算的正是这个。它会：
1. 用 softmax 把 logits 转成概率
2. 取正确类别那个概率的负对数
3. 对这一批里所有 token 求平均

### 为什么用 -log？为什么不直接用错误率？

| 做法 | 公式 | 梯度信号 |
|---|---|---|
| 错误率 | 错了是 1，对了是 0 | 梯度为零，没法优化 |
| -log(p) | -log(0.45) = 0.80 | 梯度平滑，好优化 |
| -(1-p) | -(1-0.45) = -0.55 | 对「错得很自信」的情况信号太弱 |

`-log(p)` 有个特别的性质：错得越离谱，梯度越**强**。`p=0.01` 时的梯度是 `p=0.99` 时的 100 倍。也就是说，模型从最大的错误里学得最快。

## 反向传播：用大白话讲

「模型是一个有 1.24 亿个旋钮的大数学函数。我们想知道每个旋钮该往哪边拧，才能让损失变小。」

### 链式法则的比方

假设你烤了个蛋糕，太甜了，得少放糖。可你不知道少放 1 克糖，甜度会降多少；也不知道甜度降 1 个单位，「蛋糕质量评分」会变多少。

```
∂(质量)       ∂(质量)       ∂(甜度)
────────  =  ────────  ×  ────────
 ∂(糖)        ∂(甜度)       ∂(糖)

「糖对质量      「甜度对质量     「糖对甜度
  影响多大？」    影响多大？」     影响多大？」
```

反向传播就是把这个链式法则**倒着走遍整个模型**：从损失出发，穿过每一层，一直回到嵌入层，算出每个参数对误差贡献了多少。

### 不用微积分的直观理解

```python
# 想象这段代码在训练循环里：
loss = F.cross_entropy(predictions, targets)  # 「我们错得有多离谱？」
loss.backward()                                 # 「搞清楚我们**为什么**错」

# backward() 之后，每个参数都有了一个 .grad 属性：
print(model.token_embedding.weight.grad[9246, 42])
# → 0.000342  「如果把 cat 嵌入的第 42 维调大 0.001，
#              损失会减少 0.000342」
```

> 📌 **中文版注：**严格来说，梯度为正意味着把参数调大会让损失**增加**，所以优化器会把它往反方向调。这里原文是为了直观做了简化。

## 用 AdamW 做梯度下降

### 最简单的梯度下降

```
weight = weight - learning_rate × gradient
```

意思是：「梯度说『往左』，就往左走一小步。」

### AdamW 的三个改进

1. **动量（β₁ = 0.9）：**记住**方向**。像一个滚下山的球，越滚越快。这能把带噪声的梯度变得平滑。

2. **自适应学习率（β₂ = 0.95）：**每个参数根据自己最近动得多不多，有自己的学习率。很少变化的参数走大步，来回晃的参数走小步。

3. **解耦的权重衰减：**直接把权重往零的方向收一收（防止它们变得太大）。和普通的 Adam 不同，这一步和梯度缩放是分开的。

```
AdamW 的一次更新：
  momentum       = β₁ × old_momentum + (1-β₁) × gradient
  velocity       = β₂ × old_velocity + (1-β₂) × gradient²
  corrected_m    = momentum / (1 - β₁^t)     （偏差修正）
  corrected_v    = velocity / (1 - β₂^t)     （偏差修正）
  weight         = weight (1 - lr × weight_decay)  （解耦！）
  weight         = weight - lr × corrected_m / (√corrected_v + ε)
```

## 混合精度训练

### Float32、BFloat16 和 Float16

| 格式 | 位数 | 指数位 | 尾数位 | 范围 | 精度 |
|---|---|---|---|---|---|
| Float32 | 32 | 8 | 23 | ±3.4 × 10³⁸ | 7 位十进制有效数字 |
| Float16 | 16 | 5 | 10 | ±65,504 | 3 位十进制有效数字 |
| **BFloat16** | 16 | 8 | 7 | ±3.4 × 10³⁸ | 2 位十进制有效数字 |

**为什么用 BFloat16：**范围和 float32 一样（不会溢出！），但内存减半、矩阵乘法快一倍。精度比 float16 低，但神经网络不需要很高的精度，对舍入误差很有韧性。

**我们的做法：**前向计算用 bfloat16（快），主权重保留 float32（更新准确）。

```python
# autocast 上下文：在安全的地方自动使用 bfloat16
with torch.amp.autocast(device.type, enabled=use_amp):
    _, loss = model(input_ids, targets=target_ids)

# scaler 负责 float16 的损失缩放，现代 GPU 上用 bfloat16 其实不需要，
# 留着是为了兼容
scaler.scale(loss).backward()
scaler.step(optimizer)
```

## 梯度累积

**问题：**你想要等效 batch 大小为 32，可 GPU 只装得下 4。

**办法：**用 batch=4 跑 4 次前向计算，把梯度累积（加）起来，再做**一次**优化器更新。数学上这和 batch=32 等价。

```python
# 不这样做：
for batch_32 in data:  # GPU 内存装不下！
    loss = model(batch_32)
    loss.backward()
    optimizer.step()

# 而是这样做：
for i in range(4):
    loss = model(batch_4)           # batch_4 装得下
    (loss / 4).backward()           # 缩放：每个小 batch 贡献 1/4
                                    # 梯度会在 .grad 属性里**累积**
optimizer.step()                    # 4 个小 batch 一起更新一次
optimizer.zero_grad()              # 清零，准备下一轮累积
```

## 过拟合：模型「死记硬背」

**表现：**训练损失一直在降，可生成的文本越来越差：车轱辘话、胡言乱语，或者一字不差地照抄训练数据。

**原因：**模型把训练数据背了下来，而不是学会了通用的语言规律。

**怎么防：**
| 技巧 | 怎么起作用 |
|---|---|
| **Dropout（0.1）** | 训练时随机关掉 10% 的神经元，逼模型学出冗余 |
| **权重衰减（0.1）** | 让权重保持较小，权重大 → 容易死记硬背 |
| **数据量大、多样** | 数据越多，越难全部背下来 |
| **提前停止** | 验证集损失不再下降时就停止训练 |
| **梯度裁剪** | 防止少数样本主导权重更新 |

## 完整的训练代码

### 数据集

```python
import torch
from torch.utils.data import Dataset


class TextDataset(Dataset):
    """
    做什么：把文本数据切成训练用的小段。
    为什么：模型要学的是预测下一个 token。每一段都提供
           用于「预测下一个 token」的输入和目标。

           每条样本：对所有位置 t，输入是 input[t]，目标是 target[t+1]。
           这叫「teacher forcing」：训练时每个位置都直接告诉模型正确答案。
    """

    def __init__(self, texts: list[str], tokenizer, max_seq_len: int = 1024):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

        # ===== 用 EOS 作分隔，把所有文本拼起来 =====
        # 为什么：EOS 防止模型在不相关的文档之间学到虚假的联系。
        all_tokens = []
        for text in texts:
            tokens = tokenizer.encode(text)
            all_tokens.extend(tokens)
            all_tokens.append(tokenizer.eos_token_id)  # 文档边界标记

        self.tokens = torch.tensor(all_tokens, dtype=torch.long)
        print(f"Total tokens in dataset: {len(self.tokens):,}")

    def __len__(self) -> int:
        """一共有多少段。每段用 max_seq_len+1 个 token。"""
        return (len(self.tokens) - 1) // self.max_seq_len

    def __getitem__(self, idx: int) -> tuple:
        """
        返回一段的 (input_ids, target_ids)。
        目标比输入错开 1 个位置：

        tokens:    [The,  cat,  sat,  on,   the,  mat,  EOS,  The,  dog,  ...]
        idx=0:     [The,  cat,  sat,  on,   the]     ← input_ids
                   [cat,  sat,  on,   the,  mat]     ← target_ids（错开一位）
        """
        start = idx * self.max_seq_len
        end = start + self.max_seq_len
        input_ids = self.tokens[start:end]
        target_ids = self.tokens[start + 1 : end + 1]
        return input_ids, target_ids
```

### 加载数据

```python
from datasets import load_dataset


def load_training_data(max_samples: int = None):
    """下载 WikiText-103：干净的维基百科文本。"""
    print("Loading dataset: wikitext-103-raw-v1...")
    dataset = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    texts = [item["text"] for item in dataset if item["text"].strip()]
    if max_samples:
        texts = texts[:max_samples]
    print(f"Loaded {len(texts):,} documents")
    return texts
```

> 📌 **中文版注：**国内下载 WikiText-103 前，先设置环境变量 `HF_ENDPOINT=https://hf-mirror.com`，详见 [README](../README.md) 的「快速开始」。

### 学习率调度器

```python
import math


class CosineWarmupScheduler:
    """
    做什么：分三个阶段的学习率安排。
    为什么：预热防止一开始就不稳定，余弦衰减让收敛更平滑，
           设一个最低值防止学习率降到零。

    阶段 1（预热）：  学习率：0 → max_lr（在 warmup_steps 步内线性增加）
    阶段 2（衰减）：  学习率：max_lr → min_lr（按余弦曲线）
    阶段 3（最低值）：学习率：min_lr（保持不变）
    """
    def __init__(self, optimizer, warmup_steps, max_steps, max_lr=3e-4, min_lr=1e-5):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.max_lr = max_lr
        self.min_lr = min_lr
        self.current_step = 0

    def get_lr(self) -> float:
        step = self.current_step
        if step < self.warmup_steps:
            return self.max_lr * step / self.warmup_steps
        if step < self.max_steps:
            progress = (step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
            cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
            return self.min_lr + (self.max_lr - self.min_lr) * cosine_decay
        return self.min_lr

    def step(self):
        lr = self.get_lr()
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = lr
        self.current_step += 1

    def state_dict(self):
        return {"current_step": self.current_step}

    def load_state_dict(self, state_dict):
        self.current_step = state_dict["current_step"]
```

### 优化器

```python
def create_optimizer(model, config):
    """
    做什么：AdamW，参数分成两组（做 / 不做权重衰减）。
    为什么：归一化层和偏置**不应该**做权重衰减，否则会把它们
           往零推，破坏归一化的效果。

    第 1 组（weight_decay > 0）：线性层权重、嵌入
    第 2 组（weight_decay = 0）：偏置、RMSNorm、LayerNorm
    """
    decay_params = []
    no_decay_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.dim() <= 1 or "norm" in name.lower() or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": config.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
        betas=config.betas,
        eps=config.eps,
    )
```

### 训练循环

```python
import torch
import time
import os


def train(model, train_dataset, config, device, save_dir="checkpoints"):
    """
    做什么：主训练循环。
    为什么：反复执行：前向 → 反向 → 更新，并定期记录日志、保存检查点。
    """
    os.makedirs(save_dir, exist_ok=True)
    model = model.to(device)
    model.train()

    dataloader = torch.utils.data.DataLoader(
        train_dataset, batch_size=config.batch_size,
        shuffle=True, drop_last=True, num_workers=4, pin_memory=True,
    )

    optimizer = create_optimizer(model, config)
    scheduler = CosineWarmupScheduler(
        optimizer, warmup_steps=config.warmup_steps,
        max_steps=config.max_steps, max_lr=config.learning_rate,
    )

    use_amp = device.type != "cpu"
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp) if use_amp else None

    step = 0
    total_loss = 0.0
    loss_history = []
    best_loss = float("inf")
    start_time = time.time()

    print(f"\n{'='*60}")
    print(f"Training! Params: {model.get_num_params():,} | Device: {device}")
    print(f"Effective batch: {config.batch_size * config.grad_accum_steps}")
    print(f"{'='*60}\n")

    while step < config.max_steps:
        for batch_idx, (input_ids, target_ids) in enumerate(dataloader):
            if step >= config.max_steps:
                break

            input_ids = input_ids.to(device, non_blocking=True)
            target_ids = target_ids.to(device, non_blocking=True)

            # ===== 前向：预测下一个 token，量一下误差 =====
            with torch.amp.autocast(device.type, enabled=use_amp):
                _, loss = model(input_ids, targets=target_ids)
            loss = loss / config.grad_accum_steps

            # ===== 反向：算出该怎么改进 =====
            if scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            total_loss += loss.item() * config.grad_accum_steps

            # ===== 更新：每 grad_accum_steps 步优化一次 =====
            if (batch_idx + 1) % config.grad_accum_steps == 0:
                if scaler:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                if scaler:
                    scaler.step(optimizer); scaler.update()
                else:
                    optimizer.step()

                optimizer.zero_grad()
                scheduler.step()
                step += 1

                # 每 100 步记一次日志
                if step % 100 == 0 or step == 1:
                    avg_loss = total_loss / (100 if step > 0 else 1)
                    elapsed = time.time() - start_time
                    tps = (step * config.batch_size * config.grad_accum_steps
                           * config.max_seq_len) / elapsed
                    print(f"Step {step:>6,}/{config.max_steps:,} | "
                          f"Loss: {avg_loss:.4f} | LR: {scheduler.get_lr():.2e} | "
                          f"Toks/sec: {tps:,.0f}")
                    loss_history.append((step, avg_loss))
                    total_loss = 0.0

                # 每 5000 步保存一次检查点
                if step % 5000 == 0:
                    checkpoint = {
                        "step": step, "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict(),
                        "loss": avg_loss, "config": config,
                    }
                    torch.save(checkpoint, f"{save_dir}/checkpoint_step_{step}.pt")
                    print(f"   Saved checkpoint at step {step}")
                    if avg_loss < best_loss:
                        best_loss = avg_loss
                        torch.save(checkpoint, f"{save_dir}/best_model.pt")

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"Done! {total_time/60:.1f} min | Best loss: {best_loss:.4f}")
    print(f"{'='*60}\n")
    return loss_history


def plot_loss(loss_history, save_path="loss_curve.png"):
    """
    做什么：把训练进度画出来。
    为什么：看损失曲线能诊断问题：
           ↘ 稳步下降：训练正常
           → 一条平线：卡住了（调高学习率，检查数据）
           ↗ 往上走：过拟合（加大 dropout、权重衰减）
           ⚡ 突然飙升：不稳定（调低学习率，延长预热）
    """
    import matplotlib.pyplot as plt
    steps, losses = zip(*loss_history)
    plt.figure(figsize=(10, 5))
    plt.plot(steps, losses)
    plt.xlabel("Training Step"); plt.ylabel("Loss")
    plt.title("GPT Training Loss")
    plt.grid(True, alpha=0.3)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()
    print(f"Loss curve saved to {save_path}")
```

> 📌 **中文版注：**Windows 上 `DataLoader` 的 `num_workers=4` 有时会因为多进程启动方式报错。遇到问题可以先改成 `num_workers=0` 再试。

---

**上一章：**[第 7 章：完整的 GPT 模型](07_gpt_model.md)
**下一章：**[第 9 章：推理](09_inference.md)

---

<sub>本章译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
