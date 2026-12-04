# 第 10 章：完整脚本（main.py）

完整的、能直接运行的训练脚本就是仓库根目录下的 `main.py`。

分词器、模型、训练循环、推理，全部都写在这一个文件里。克隆仓库之后，一条命令就能跑起来：

```bash
python main.py
```

默认用的是一个迷你模型（d_model=256，4 层，4 个头），在 5000 篇维基百科文章上训练 500 步。CPU 上大约 2 到 5 分钟，GPU 上几秒钟。脚本里还有一份注释掉的 GPT-2 small 配置（768 维，12 层，12 个头），等你有 GPU 时可以用。

训练完成后，它会把检查点保存到 `checkpoints/model.pt`，画出损失曲线，再用几个提示词生成示例文本。

> 📌 **中文版注：**国内运行前记得先设置 `HF_ENDPOINT=https://hf-mirror.com`，否则下载 WikiText 数据集可能会失败。详见 [README](../README.md) 的「快速开始」。

---

**上一章：**[第 9 章：推理](09_inference.md)
**下一章：**[第 11 章：术语表](11_glossary.md)

---

<sub>本章译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
