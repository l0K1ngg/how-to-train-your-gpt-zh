"""
用中文训练你的 GPT（中文版新增内容，原教程没有这一部分）

做什么：在中文维基百科上训练一个中文分词器，再用它训练和 main.py 完全相同的 GPT 模型，
        最后让模型用中文续写。
为什么：原教程用 GPT-2 的英文分词器和英文数据，模型只会说英文；
        GPT-2 分词器切中文时一个字常常要拆成 2~3 个 token，又慢又浪费。

用法（在仓库根目录运行）：
    python chinese/train_chinese.py                 # 默认：CPU 也能跑的小模型
    python chinese/train_chinese.py --size gpu      # 有 NVIDIA 显卡时用更大的模型
    python chinese/train_chinese.py --text my.txt   # 用你自己的 txt 语料（每行一段）
"""

import argparse
import itertools
import os
import sys
import time

# 为什么：国内直连 Hugging Face 经常失败，默认走 hf-mirror 镜像；已经设置过就不覆盖
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

import torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

# 为什么：模型、数据集、训练循环全部复用原教程 main.py 里的实现，只换分词器和数据
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import GPT, GPTConfig, TextDataset, train, plot_loss, find_device  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EOS = "<|endoftext|>"


# ===== 第 1 步：准备中文语料 =====
def load_chinese_texts(num_docs, text_file=None):
    """返回一个字符串列表，每个元素是一篇文章或一段话。"""
    if text_file:
        # 做什么：读取用户自己的语料，一行算一段，跳过太短的行
        with open(text_file, encoding="utf-8") as f:
            texts = [line.strip() for line in f if len(line.strip()) >= 10]
        print(f"从 {text_file} 读到 {len(texts):,} 段文本")
        return texts[:num_docs] if num_docs else texts

    from datasets import load_dataset
    # 做什么：流式读取清洗过的中文维基百科（约 25 万篇），只取前 num_docs 篇
    # 为什么：流式读取不用先下载整个数据集，取多少下多少
    ds = load_dataset("pleisto/wikipedia-cn-20230720-filtered", split="train", streaming=True)
    texts = [row["completion"] for row in itertools.islice(ds, num_docs)]
    print(f"读到 {len(texts):,} 篇中文维基文章，共 {sum(map(len, texts)):,} 个字符")
    return texts


# ===== 第 2 步：训练中文分词器 =====
def train_tokenizer(texts, vocab_size, save_path):
    """在语料上训练一个字节级 BPE 分词器（和 GPT-2 同一种算法，只是在中文上学合并规则）。"""
    tok = Tokenizer(models.BPE())
    # 为什么：字节级预分词保证任何字符（包括生僻字、emoji）都能被编码，不会出现未知词
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    start = time.time()
    tok.train_from_iterator(texts, trainer)
    tok.save(save_path)
    print(f"分词器训练完成，用时 {time.time() - start:.0f} 秒，词表 {tok.get_vocab_size():,}，已保存到 {save_path}")
    return tok


class ChineseTokenizer:
    """包装成和 main.py 里 SimpleTokenizer 一样的接口，这样 TextDataset 可以直接用。"""

    def __init__(self, tok):
        self.tok = tok
        self.eos_token = EOS
        self.eos_token_id = tok.token_to_id(EOS)

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(ids)

    @property
    def vocab_size(self):
        return self.tok.get_vocab_size()


# ===== 第 3 步：对比分词效率 =====
def compare_tokenizers(ours, sample_texts):
    """看同一段中文，各个分词器要用多少个 token。token 越少，同样的上下文窗口能装下的字越多。"""
    chars = sum(map(len, sample_texts))
    rows = [("本章训练的中文分词器", ours)]
    for name, repo in [("GPT-2（原教程用的）", "gpt2"), ("Qwen2.5", "Qwen/Qwen2.5-0.5B")]:
        try:
            rows.append((name, Tokenizer.from_pretrained(repo)))
        except Exception as e:  # 为什么：对比只是锦上添花，下载失败不影响训练
            print(f"（跳过 {name}：{e.__class__.__name__}）")
    print(f"\n{'分词器':<22}{'词表大小':>10}{'每个汉字平均 token 数':>16}")
    for name, tk in rows:
        n = sum(len(tk.encode(t).ids) for t in sample_texts)
        print(f"{name:<22}{tk.get_vocab_size():>10,}{n / chars:>16.2f}")
    print()


# ===== 第 4 步：训练和生成 =====
SIZES = {
    # CPU 也能跑：约 620 万参数，几分钟到十几分钟
    "tiny": dict(d_model=256, num_heads=4, num_layers=4, max_seq_len=128,
                 batch_size=8, grad_accum_steps=2, max_steps=1000, warmup_steps=100),
    # 需要 NVIDIA 显卡（8GB 以上显存）：约 3800 万参数
    "gpu": dict(d_model=512, num_heads=8, num_layers=8, max_seq_len=256,
                batch_size=16, grad_accum_steps=2, max_steps=5000, warmup_steps=300),
}


def main():
    parser = argparse.ArgumentParser(description="用中文训练你的 GPT")
    parser.add_argument("--size", choices=SIZES, default="tiny")
    parser.add_argument("--docs", type=int, default=20000, help="用多少篇维基文章（或 txt 里多少行）")
    parser.add_argument("--vocab", type=int, default=8000, help="分词器词表大小")
    parser.add_argument("--steps", type=int, default=None, help="覆盖默认的训练步数")
    parser.add_argument("--text", default=None, help="用自己的 txt 语料代替中文维基")
    args = parser.parse_args()

    texts = load_chinese_texts(args.docs, args.text)
    # 为什么：留出最后 2% 不参与分词器训练，用来公平地比较分词效率
    split = max(1, int(len(texts) * 0.98))
    train_texts, held_out = texts[:split], texts[split:] or texts[-1:]

    tok_path = os.path.join(HERE, f"tokenizer_zh_{args.vocab}.json")
    tok = train_tokenizer(train_texts, args.vocab, tok_path)
    compare_tokenizers(tok, held_out)
    tokenizer = ChineseTokenizer(tok)

    cfg = dict(SIZES[args.size])
    if args.steps:
        cfg["max_steps"] = args.steps
    config = GPTConfig(vocab_size=tokenizer.vocab_size, learning_rate=3e-4, **cfg)

    device = find_device()
    print(f"设备：{device}")
    dataset = TextDataset(train_texts, tokenizer, max_seq_len=config.max_seq_len)
    print(f"训练数据：{len(dataset.tokens):,} 个 token，切成 {len(dataset):,} 段")

    model = GPT(config)
    print(f"模型参数：{model.get_num_params():,}\n")
    loss_history = train(model, dataset, config, device, steps=config.max_steps)
    plot_loss(loss_history, save_path=os.path.join(HERE, f"loss_zh_{args.size}.png"))

    print("\n" + "=" * 50 + "\n生成\n" + "=" * 50)
    for prompt in ["中国的首都", "人工智能是", "长江发源于", "北京大学"]:
        ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long, device=device)
        out = model.generate(ids, max_new_tokens=60, temperature=0.8, top_k=50)
        print(f"提示：{prompt}\n续写：{tokenizer.decode(out[0].tolist())}\n" + "-" * 50)

    os.makedirs(os.path.join(HERE, "checkpoints"), exist_ok=True)
    ckpt = os.path.join(HERE, "checkpoints", f"model_zh_{args.size}.pt")
    torch.save({"model_state_dict": model.state_dict(), "config": config, "tokenizer": tok_path}, ckpt)
    print(f"模型已保存到 {ckpt}")


if __name__ == "__main__":
    main()
