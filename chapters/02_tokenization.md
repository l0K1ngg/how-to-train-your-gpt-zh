# 第 2 章：分词，把文字变成数字

## 给 5 岁小孩的比方

电脑只认**数字**。它不知道字母「A」是什么意思，只知道「65」（A 的 ASCII 码）。所以在把文字喂给神经网络之前，得先把文字转成数字。

最简单的办法：**给每个词编一个号**：
```
"cat"  ->  9246
"sat"  ->  6734
"on"   ->   389
"the"  ->   279
"mat"  -> 16789
```

可英语有几十万个词。「antidisestablishmentarianism」这种词真的值得单独占一个编号吗？还有「skibidi」这种建词表时还不存在的新词，又怎么办？

## 解决办法：子词分词（BPE）

我们不按整词切，而是把文本切成**常见的子词片段**：

```
"unbelievably" -> "un" + "believ" + "ably"
"running"      -> "runn" + "ing"
"cats"         -> "cat" + "s"
"lower"        -> "low" + "er"
"GPT"          -> "G" + "P" + "T"
```

这就是**字节对编码（Byte Pair Encoding，BPE）**，GPT-2、GPT-3、GPT-4 和大多数现代模型用的正是这个算法。

### BPE 怎么工作：一步步来

BPE 一开始把每个字符都当成一个「token」，然后反复把出现次数最多的那一对合并起来：

**初始文本：**`"low lower lowest"`

```
第 0 步（初始状态，每个字符是一个 token）：
l o w _ l o w e r _ l o w e s t

第 1 步（出现最多的一对：'l'+'o' -> 'lo'）：
lo w _ lo w e r _ lo w e s t

第 2 步（出现最多的一对：'lo'+'w' -> 'low'）：
low _ low e r _ low e s t

第 3 步（出现最多的一对：'e'+'s' -> 'es'）：
low _ low e r _ low es t

第 4 步（出现最多的一对：'es'+'t' -> 'est'）：
low _ low e r _ low est

第 5 步（出现最多的一对：'low'+'_' -> 'low_'）：
low_ low e r _ low_ est
```

合并得足够多次以后，就得到这样一个词表：`{l, o, w, e, r, s, t, _, lo, ow, low, er, es, est, low_}`

这样一来，就算是从没见过的新词，也能用这些片段拼出来：

```
"lowest"  -> "low" + "est"     （两块都在词表里！）
"slower"  -> "s" + "low" + "er" （以前没见过，照样能拼！）
```

### BPE 为什么比按整词分词好

| 问题 | 按整词 | BPE |
|---|---|---|
| 「running」和「run」 | 两个不同的 token，看不出有关系 | 「runn」+「ing」，模型能看出它们的联系 |
| 新词「rizz」 | 未知 token，模型直接懵 | 「r」+「i」+「z」+「z」，退回到字符也能处理 |
| 词表大小 | 50 万以上（生僻词太多） | 5 万（刚好，效率高） |
| Unicode / emoji | 经常出错 | 能退回到字符级，永远不会失败 |

### 特殊字符和 emoji 怎么办？

BPE 处理的是**字节**，不是字符。所以凡是能表示成字节的东西它都能分词：emoji、中文、代码、LaTeX，甚至二进制数据：

```
"Hello 😊"  ->  ["Hello", " Ġ", "😊"]    (Ġ = GPT 分词器里表示空格的前缀)
"你好"       ->  按 UTF-8 字节分词
"def foo():"->  ["def", "Ġfoo", "()", ":"]
```

> 📌 **中文版注：中文的情况**。GPT-2 的词表主要是在英文语料上学出来的，中文常用字的组合很少被合并，一个汉字经常要拆成好几个字节级 token，同样长度的中文会比英文用掉多得多的 token。后来的分词器（比如 GPT-4o 用的 `o200k_base`，以及 Qwen、DeepSeek 的分词器）专门加入了大量中文语料，对中文就省得多。想亲眼看看，可以把下面测试代码里的英文句子换成中文跑一下。

### GPT 分词器的约定

| Token | 例子 | 含义 |
|---|---|---|
| 普通 token | `"cat"`、`"the"`、`"ing"` | 普通的子词片段 |
| 带空格前缀 | `"Ġcat"`、`"Ġthe"` | 这个词前面有空格（Ġ 是一个特殊字符） |
| `<\|endoftext\|>` | EOS token | 标记一篇文档结束，对训练至关重要 |
| 大写字母 | `"The"` 和 `"the"` | 是不同的 token！大小写有区别 |

### EOS token 为什么重要

`<|endoftext|>`（End Of Sequence，序列结束）这个 token **非常关键**，却经常被忽略：

```python
# 没有 EOS：两篇文档被粘在了一起
doc1 = "The cat sat."     # tokens: [464, 3797, 3332, 13]
doc2 = "The dog ran."     # tokens: [464, 3290, 3407, 13]
# 结果：[464, 3797, 3332, 13, 464, 3290, 3407, 13]
# 模型看到的是："...sat. The dog ran." 以为这是同一篇文档
# 学到的是："sat." 后面经常跟着 "The"，这是错的！

# 有 EOS：文档被分开了
tokens = [464, 3797, 3332, 13, EOS, 464, 3290, 3407, 13, EOS]
# 模型学到：EOS 的意思是「这里结束了，下一个 token 和前面无关」
```

## 分词器代码（带注释）

```python
from dataclasses import dataclass
import tiktoken


@dataclass
class TokenizerConfig:
    """
    做什么：把分词器的所有设置放在一处。
    为什么：就像一张菜谱卡，整个项目都按它来，保持一致。
           改一个值，所有地方自动跟着变。
    """
    name: str = "gpt2"                # 做什么：用 GPT-2 预训练好的 BPE 分词器
                                       # 为什么：和 GPT-3/4 同一种 BPE，5 万次合并，
                                       #        在几十亿篇文档上经受过考验，
                                       #        而且已经训练好了（省下几周工作量）
    vocab_size: int = 50257           # 做什么：不同 token 的总数
                                       # 为什么：50,257 正好是 GPT-2 的词表大小
                                       #        （5 万次合并 + 256 个字节 token + 1 个 EOS）
                                       #        这个数「刚刚好」：
                                       #        大到能装下生僻的子词，
                                       #        小到矩阵运算依然很快


class SimpleTokenizer:
    """
    做什么：给 tiktoken 包一层，提供友好、统一的接口。
    为什么：tiktoken 原始的 API 比较底层（每次调用都要指定
           allowed_special）。包一层以后，编码和解码就很简单：
           调用 .encode("hello") 就能拿到 token。

           它还统一处理了 EOS token，准备训练数据时
           不会一不小心忘了加。
    """

    def __init__(self, config: TokenizerConfig = None):
        """
        做什么：用 GPT-2 的 BPE 词表初始化分词器。
        为什么：我们用预训练好的分词器，因为：
               1. 从头训练分词器要花几周的 CPU 时间
               2. GPT-2 的分词器开源、快、经过充分测试
               3. 和线上模型用同一个分词器，我们的代码
                  分词结果就和 GPT-3 完全一样
        """
        self.config = config or TokenizerConfig()

        # 做什么：从 tiktoken 加载 GPT-2 的编码
        # 为什么：tiktoken 存着预训练好的 BPE 合并表。
        #        get_encoding("gpt2") 加载的就是 GPT-2 训练时
        #        用的那 5 万条合并规则。
        self.enc = tiktoken.get_encoding(self.config.name)

        # 做什么：定义 EOS（序列结束）token 并编码
        # 为什么：<|endoftext|> 是标记文档边界的特殊 token。
        #        训练时我们在每两篇文档之间插入它，
        #        让模型知道一段文字在哪结束、另一段从哪开始。
        self.eos_token = "<|endoftext|>"       # 它的字符串形式
        self.eos_token_id = self.enc.encode(    # 转成它的 token ID
            self.eos_token,
            allowed_special={self.eos_token}    # 为什么：出于安全考虑，tiktoken 默认
                                                #        不允许编码特殊 token，
                                                #        必须明确允许 EOS。
        )[0]  # 取 [0]，因为 encode() 返回列表，我们只要那一个 ID

    def encode(self, text: str) -> list[int]:
        """
        做什么：把文字变成一串整数 token ID。
        为什么：神经网络只吃数字。"Hello world" 这样的字符串
               对矩阵乘法来说毫无意义。

        例子："Hello world" -> [15496, 995]

        内部原理：tiktoken 按预训练的 BPE 合并表把文本切成子词片段，
        再到词表里查每个片段的 ID。
        """
        # 做什么：用 tiktoken 基于 C/Rust 的高速编码器
        # 为什么：tiktoken 是用 Rust 写的，不是 Python。
        #        它每秒能处理几百 MB 文本。
        #        纯 Python 写的 BPE 分词器会慢 100 倍。
        return self.enc.encode(text, allowed_special={self.eos_token})

    def decode(self, ids: list[int]) -> str:
        """
        做什么：把 token ID 变回人能读的文字。
        为什么：推理时模型生成的是一串 token ID，
               得转回文字，人才能看懂输出。

        例子：[15496, 995] -> "Hello world"
        """
        return self.enc.decode(ids)

    @property
    def vocab_size(self) -> int:
        """
        做什么：词表里一共有多少个不同的 token。
        为什么：这个数决定了模型输出层的大小。最后那个 Linear 层
               必须有 vocab_size 个输出（给每个可能的下一个 token 打一个分）。

               50,257 意味着模型每次预测下一个词，
               都要从 50,257 个选项里挑。
        """
        return self.config.vocab_size


# ===== 做什么：快速自测 =====
# 为什么：组合之前，先把每个组件单独测一遍。
#        「分词器能用吗？」这个检查只要 5 秒，
#        却能省下调试训练循环的好几个小时。
if __name__ == "__main__":
    tokenizer = SimpleTokenizer()

    # 测试 1：普通文本
    test_text = "The cat sat on the mat."
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    print(f"Test 1 — Basic:")
    print(f"  Original: '{test_text}'")
    print(f"  Encoded:  {encoded}")
    print(f"  Decoded:  '{decoded}'")
    print(f"  Match:    {test_text == decoded}")

    # 测试 2：EOS token
    eos = tokenizer.encode(tokenizer.eos_token)
    print(f"\nTest 2 — EOS token:")
    print(f"  String: '{tokenizer.eos_token}'")
    print(f"  Token ID: {tokenizer.eos_token_id}")
    print(f"  Encode result: {eos}")

    # 测试 3：生僻词 / 没见过的词
    rare = tokenizer.encode("antidisestablishmentarianism")
    decoded_rare = tokenizer.decode(rare)
    print(f"\nTest 3 — Rare word:")
    print(f"  Encoded: {rare}")
    print(f"  Pieces:  {[tokenizer.decode([t]) for t in rare]}")
    print(f"  Decoded: '{decoded_rare}'")

    # 测试 4：emoji / Unicode
    emoji = tokenizer.encode("Hello 😊 world")
    print(f"\nTest 4 — Emoji:")
    print(f"  Encoded: {emoji}")
    print(f"  Decoded: '{tokenizer.decode(emoji)}'")

    print(f"\n  Vocab size: {tokenizer.vocab_size:,}")
```

**预期输出：**
```
Test 1 — Basic:
  Original: 'The cat sat on the mat.'
  Encoded:  [464, 3797, 3332, 319, 262, 2603, 13]
  Decoded:  'The cat sat on the mat.'
  Match:    True

Test 2 — EOS token:
  String: '<|endoftext|>'
  Token ID: 50256
  Encode result: [50256]

Test 3 — Rare word:
  Encoded: [378, 420, 1634, 2013, 82, 622, 441, 979, 389]
  Pieces:  ['ant', 'idis', 'establish', 'ment', 'ar', 'ian', 'ism']
  Decoded: 'antidisestablishmentarianism'

Test 4 — Emoji:
  Encoded: [15496, 52430, 23530, 248, 995]
  Decoded: 'Hello 😊 world'

  Vocab size: 50,257
```

> 📌 **中文版注**：国内运行时，`tiktoken.get_encoding("gpt2")` 第一次要从 OpenAI 的服务器下载词表文件，可能会超时。可以先在能访问的环境下运行一次，词表会被缓存到本地；也可以设置环境变量 `TIKTOKEN_CACHE_DIR` 指向一个放好词表文件的目录。

---

**上一章：**[第 1 章：环境和工具](01_setup.md)
**下一章：**[第 3 章：嵌入](03_embeddings.md)

---

<sub>本章译自 [How to Train Your GPT](https://github.com/raiyanyahya/how-to-train-your-gpt)（作者 Raiyan Yahya，MIT 协议）。</sub>
