# Introduction

This book builds a deep learning library from scratch, one chapter at a time, and explains every line on the way.

By the end, you will know what happens inside a neural network, why it learns, and how a language model writes text. Not as magic: as code you have read and run yourself.

::: warning Made to learn, not for serious projects
smolbrain is here to understand how deep learning works, by reading and running every piece. For a real project (a product, research, a model others depend on), use **PyTorch**: faster, bigger, kept by thousands of people. When you're done with the book, [After the book: from smolbrain to PyTorch](/book/to-pytorch) is the bridge.
:::

## Who it is for

Anyone who knows a bit of Python: variables, functions, loops, lists. That's all.

- **No math background needed.** Each idea is explained with words and small numbers first. The math comes after, only when it helps.
- **No machine learning background needed.** Chapter 1 starts from plain numbers.

## How to read it

Each chapter matches one part of the smolbrain code:

1. **The idea**, explained with an everyday picture.
2. **The code you write** with smolbrain.
3. **Under the hood**: the smolbrain source that makes it work, with links to the real files.
4. **Try it**: small exercises, with answers you can unfold.

You can stop after step 2 and still use smolbrain. Step 3 is where you really learn.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install smolbrain
```

To read and change its source while you follow the book, install it from GitHub instead:

```bash
git clone https://github.com/JonGaius/smolbrain.git
cd smolbrain
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

Check that it works:

```python
import smolbrain as sb
print(sb.__version__)
```

## The chapters

| # | Chapter | Status |
|---|---|---|
| 1 | [Your brain is just numbers](./01-numbers) | ✅ Ready |
| 2 | [The building blocks: neurons and layers](./02-neurons) | ✅ Ready |
| 3 | [Being wrong less: losses, optimizers, training](./03-being-wrong-less) | ✅ Ready |
| 4 | [Building a brain](./04-building-a-brain) | ✅ Ready |
| 5 | [What the brain learns from: datasets](./05-data) | ✅ Ready |
| 6 | [Did it really learn? Checking a brain's work](./06-did-it-really-learn) | ✅ Ready |
| 7 | [Keeping a brain around: `.smol` files](./07-keeping-a-brain) | ✅ Ready |
| 8 | [Seeing things: pattern finders and shrinking](./08-seeing-things) | ✅ Ready |
| 9 | [Doing more with less: budget and squeezing](./09-doing-more-with-less) | ✅ Ready |
| 10 | [Paying attention: reading words in order](./10-paying-attention) | ✅ Ready |
| 11 | [Brains that write: a small language model](./11-brains-that-write) | ✅ Ready |
| 12 | [Learning a bit more: a real language model, talking, LoRA](./12-learning-a-bit-more) | ✅ Ready |
| 13 | [In French: the same library, another language](./13-in-french) | ✅ Ready |
| 14 | [Faster: a few lines of C](./14-faster) | ✅ Ready |

**Bonus chapters:** other kinds of brains.

| # | Chapter | Status |
|---|---|---|
| 15 | [Copying itself: autoencoders, and a first dream](./15-copying-itself) | ✅ Ready |
| 16 | [Who knows whom: learning from a graph](./16-who-knows-whom) | ✅ Ready |
| 17 | [Making things up: a forger, a detective, and a cleaner](./17-making-things-up) | ✅ Ready |

**After the book:** [from smolbrain to PyTorch](./to-pytorch), for real projects. The same brain in both, the names side by side, the traps, and how to take your brain along.

The full plan is on the [roadmap](/project/roadmap).

## Looking for a kind of network?

Each one has its chapter, and its serious names in the [dictionary](/reference/dictionary).

| You're looking for | Chapter | In smolbrain |
|---|---|---|
| A plain neural network (MLP, dense layers) | [2](./02-neurons), [4](./04-building-a-brain) | `sb.neurons`, `sb.Brain` |
| A **CNN** (convolutions, pooling) | [8](./08-seeing-things) | `sb.pattern_finder`, `sb.shrink` |
| An **RNN**, a **GRU** | [10](./10-paying-attention) | `sb.remembers_order` |
| Attention, a **transformer** | [10](./10-paying-attention) | `sb.pay_attention`, `sb.thinking_block` |
| A language model (**LLM**), a tokenizer | [11](./11-brains-that-write) | `sb.Blabber`, `sb.Chopper` |
| A pretrained LLM, chat, **LoRA**, **QLoRA** | [12](./12-learning-a-bit-more) | `sb.summon`, `bro.talk`, `bro.learn_a_bit_more` |
| An **autoencoder**, a **VAE** | [15](./15-copying-itself) | `sb.itself`, `sb.fuzzy_middle` |
| A graph network (**GNN**, GCN) | [16](./16-who-knows-whom) | `sb.from_graph`, `sb.ask_the_neighbors` |
| A **GAN** | [17](./17-making-things-up) | `sb.forger_and_detective` |
| A **diffusion** model | [17](./17-making-things-up) | `sb.less_noise`, `bro.dream` |

::: tip Every name has a serious twin
smolbrain uses honest, slightly funny names: `find_who_to_blame()` instead of `backward()`. If you already know PyTorch, the serious names work too. Both are listed in the [dictionary](/reference/dictionary).
:::
