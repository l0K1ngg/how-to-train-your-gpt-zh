# 第 1 章：环境和工具

## 开始之前要知道的事

### 「Python 到底是什么？」

Python 就是一门**告诉电脑该干什么的语言**。你把指令写进一个 `.py` 文件，Python 一条条「读」出来，依次执行。只要你写过 Python，哪怕只是 `print("hello")`，就可以开始了。

### 「GPU 是什么？为什么需要它？」

**打个比方**：假设你要给 10000 块小瓷砖上色。

- **CPU** 像一位大师，一次只画**一块**：画得准，但慢。
- **GPU** 像 10000 个美术学生，每人同时画**一块**：虽然每个学生都没大师「聪明」，但整体快得多。

训练神经网络要做几百万次**一模一样、互不依赖的数学运算**（矩阵乘法）。GPU 有成千上万个小核心，就是为这种活设计的。训练时 GPU 能比 CPU 快 50 到 100 倍。

**一定要有 GPU 吗**？不一定。我们的迷你测试模型在 CPU 上也能跑，只是慢很多（几分钟对比几小时）。真正的训练离不开 GPU。

| 你的硬件 | 能训练什么 | 大概要多久 |
|---|---|---|
| 只有 CPU | 迷你模型（4 层，256 维） | 几小时 |
| Apple M1/M2/M3 | 小模型（12 层，768 维） | 几小时 |
| RTX 3060/4060（12GB） | GPT-2 small（1.24 亿参数） | 几小时 |
| RTX 3090/4090（24GB） | GPT-2 medium（3.5 亿） | 几小时 |
| A100（80GB） | GPT-2 large（7.74 亿） | 几小时 |

### 「虚拟环境是什么？」

虚拟环境（`venv`）就像一间**专门给这个项目用的、干干净净的空厨房**。没有它，你这个项目的食材（Python 包）就会和电脑里其他东西混在一起；两个项目要同一个包的不同版本时，就会打架。

```bash
# 建一间干净的厨房
python -m venv gpt_env

# 走进去
source gpt_env/bin/activate          # Mac/Linux
# 或者：
gpt_env\Scripts\activate             # Windows

# 现在 pip install 只会影响这间厨房
# 想离开：输入 `deactivate`
```

### 「pip 是什么？」

`pip` 是 Python 的**包安装器**。它从网上下载别人写好的代码（库），装进你的环境里。可以把它当成 Python 代码的「应用商店」。

### 「PyTorch 是什么？」

PyTorch 是我们用来搭神经网络的框架。它提供了：

| PyTorch 功能 | 干什么用 | 打个比方 |
|---|---|---|
| `torch.Tensor` | 多维数组 | 和 NumPy 数组差不多，但能放到 GPU 上 |
| `torch.nn.Module` | 搭网络的积木 | 能拼在一起的乐高块 |
| `torch.optim` | 更新权重的算法 | 机器学习里「学习」的那部分 |
| `autograd` | 自动算梯度 | 自动帮你做微积分 |
| `DataLoader` | 高效地喂数据 | 一条把训练数据送过来的传送带 |

## 一步步安装

```bash
# 第 1 步：创建虚拟环境
python -m venv gpt_env

# 第 2 步：激活它
source gpt_env/bin/activate          # Mac/Linux
# gpt_env\Scripts\activate           # Windows

# 第 3 步：安装 PyTorch（选适合你的那条）
# 只用 CPU（默认，哪里都能跑）：
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Apple 芯片（M1/M2/M3）：
# pip install torch torchvision torchaudio

# NVIDIA 显卡（CUDA 11.8）：
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# NVIDIA 显卡（CUDA 12.1，RTX 40 系列等较新的卡）：
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 第 4 步：安装其余的包
pip install tiktoken datasets numpy matplotlib

# 第 5 步：检查一切正常
python -c "import torch; print(f'PyTorch {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

> 📌 **中文版注**：国内下载慢的话，第 4 步可以加 `-i https://pypi.tuna.tsinghua.edu.cn/simple` 走清华镜像。后面用 `datasets` 下载训练数据前，先设置 `HF_ENDPOINT=https://hf-mirror.com`（Windows PowerShell 写法是 `$env:HF_ENDPOINT="https://hf-mirror.com"`），否则可能连不上 Hugging Face。

## 每个库是干什么的（详细版）

| 库 | 干什么用 | 为什么需要它 |
|---|---|---|
| **torch** | PyTorch 核心：张量、GPU 运算、自动求导 | 地基，其他东西都建在它上面 |
| **tiktoken** | OpenAI 出的高速 BPE 分词器 | 和 GPT-3.5/4 用的是同一个分词器，用 Rust 写的，非常快 |
| **datasets**（HuggingFace） | 下载并缓存训练数据 | 省得我们自己去下载、解析维基百科 |
| **numpy** | CPU 上的高速数值数组 | 方便快速处理数据（虽然大部分活 PyTorch 都包了） |
| **matplotlib** | 画图表 | 把训练损失画出来，看模型到底有没有在学 |
| **math**（内置） | sqrt、sin、cos、pi | 位置编码要用的数学常数 |
| **time**（内置） | 计时 | 记录训练速度（每秒处理多少 token） |
| **os**（内置） | 建目录、存文件 | 保存模型检查点，免得前功尽弃 |

## 完整的导入代码

```python
# ===== 做什么：Python 标准库 =====
import math              # 为什么：位置编码的数学要用 sqrt()、sin()、cos()
import time              # 为什么：测训练速度（每秒多少 token）
import os                # 为什么：建目录，保存/读取模型检查点文件
from dataclasses import dataclass  # 为什么：写一个干净的配置类，不用乱糟糟的字典

# ===== 做什么：NumPy，CPU 上的数组库 =====
import numpy as np       # 为什么：在 CPU 数组上做快速数值运算
                         #        （主要用来快速检查数据，不干重活）

# ===== 做什么：PyTorch，神经网络框架 =====
import torch             # 为什么：核心库，提供张量、GPU 支持、自动求导
import torch.nn as nn               # 为什么：神经网络的积木：
                                     #        Linear（全连接层）、Embedding（查找表）、
                                     #        Dropout（正则化）、ModuleList（把层叠起来）
import torch.nn.functional as F     # 为什么：forward() 里用到的无状态函数：
                                     #        softmax（转成概率）、
                                     #        cross_entropy（衡量预测错得多离谱）、
                                     #        silu（SwiGLU 的激活函数）
from torch.utils.data import Dataset, DataLoader  # 为什么：高效的数据管道
#                                  Dataset = 规定怎么读一条样本
#                                  DataLoader = 分批、打乱、提前预取

# ===== 做什么：tiktoken，OpenAI 的高速 BPE 分词器 =====
import tiktoken          # 为什么：和 GPT-3.5/GPT-4 一样的字节对编码（BPE）分词器
                         #        用 Rust 写的，比纯 Python 分词器快约 100 倍
                         #        能高效处理 5 万多个词的词表

# ===== 做什么：HuggingFace datasets，下载训练文本 =====
from datasets import load_dataset    # 为什么：一行代码下载 WikiText-103
                                     #        自动处理缓存（只下载一次）、
                                     #        流式读取（数据集大到硬盘放不下时用）
                                     #        和格式转换

# ===== 做什么：matplotlib，画损失曲线 =====
import matplotlib.pyplot as plt      # 为什么：把训练进度可视化
                                     #        损失在下降吗？卡住不动了吗？
                                     #        一张图胜过一千行日志

# ===== 做什么：快速检查 =====
# 为什么：写 500 行代码之前，一定先测一下环境。
#        现在发现少装一个包，能省下以后好几个小时的调试。
print("All imports ready!")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available:  {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU:             {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory:      {torch.cuda.get_device_properties(0).total_mem / 1e9:.1f} GB")
```

**预期输出（有 GPU）：**
```
All imports ready!
PyTorch version: 2.1.0
CUDA available:  True
GPU:             NVIDIA GeForce RTX 3090
GPU Memory:      24.0 GB
```

**预期输出（只有 CPU）：**
```
All imports ready!
PyTorch version: 2.1.0
CUDA available:  False
```

看到 GPU 那段输出，就可以开始训练了。只看到 CPU 也能训练，就是慢一些。不管哪种，都可以接着往下读。

> 📌 **中文版注**：较新版本的 PyTorch 里 `total_mem` 这个属性叫 `total_memory`，如果最后一行报 `AttributeError`，把它改成 `total_memory` 即可。

---

## 后面的章节怎么读

每一章都按这个套路来：

1. **打比方**：用大白话讲概念（像教 5 岁小孩那样）
2. **数学**：给出真正的公式，讲它为什么成立
3. **代码**：每一行都注明「做什么」和「为什么」
4. **图示**：用图或算例展示数据怎么流过去

觉得迷路了，就回去看比方。代码看得头大，就只看「做什么 / 为什么」的注释，它们是按从上往下读故事的方式写的。

---

**上一章：**[第 0 章：总览](00_overview.md)
**下一章：**[第 2 章：分词](02_tokenization.md)

---

<sub>本章译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
