# After the book: from smolbrain to PyTorch

**Serious names:** PyTorch, training loop, `DataLoader`, `state_dict`, Hugging Face `transformers`.

smolbrain is made **to learn** how deep learning works: every piece small enough to read, every name saying what it does, every error explaining itself. It is not made for serious projects.

For a real project (a product, research, a model other people depend on, a lot of data, a graphics card to use well), use **PyTorch**. That's not modesty, it's measured:

- **Speed.** On the same card (a Tesla T4, on Colab), the digits brain of chapter 8 learns in 14 seconds with PyTorch, 56 with smolbrain. With bigger bites: 1.1 seconds against 3.3. On a processor, PyTorch is almost twice as fast too ([the benchmarks](https://github.com/JonGaius/smolbrain/tree/main/benchmarks)).
- **Everything around it.** Thousands of trained models, libraries for images, sound and text, tools to learn on many cards at once, to serve a model to millions of people.
- **People.** PyTorch is kept by thousands of people and companies. smolbrain is a book with a library inside, kept by one person, still in alpha: names may change.

The good news: you lose nothing by switching. PyTorch does exactly what you built in this book. The names change; the ideas don't. This page is the bridge.

## The same brain, twice

The digits brain, 784 → 128 → 64 → 10, 5 rounds, bites of 32, steps of 0.001. First in smolbrain:

```python
import smolbrain as sb

sb.same_luck(0)
train = sb.datasets.digits()
test = sb.datasets.digits(test_set=True)

bro = sb.Brain("digits")
bro.thinks_with(sb.flatten(), 128, 64)
bro.answers(sb.one_of(10))
bro.be_wrong_less(train, times=5, bite_size=32, step=0.001)
bro.prove_it(test)
bro.keep("digits")
```

```
brain "digits" looks at 28 x 28 images (from the digits data)
round 1/5  wrong by 0.2409
round 2/5  wrong by 0.1016
round 3/5  wrong by 0.0715
round 4/5  wrong by 0.0545
round 5/5  wrong by 0.0441
right 9,778 times out of 10,000: 97.8%
(always answering 1 would be right 11.3% of the time)
kept brain "digits" in digits.smol: 109,386 numbers, 429.2 KB.
```

Then in PyTorch (`pip install torch torchvision`):

```python
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"

to_numbers = transforms.ToTensor()  # pixels from 0-255 to 0-1
train = datasets.MNIST("data", train=True, download=True, transform=to_numbers)
test = datasets.MNIST("data", train=False, download=True, transform=to_numbers)
train_bites = DataLoader(train, batch_size=32, shuffle=True)
test_bites = DataLoader(test, batch_size=1000)

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128), nn.ReLU(),
    nn.Linear(128, 64), nn.ReLU(),
    nn.Linear(64, 10),
).to(device)
judge = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

for epoch in range(5):
    model.train()
    total = 0.0
    for images, answers in train_bites:
        images, answers = images.to(device), answers.to(device)
        loss = judge(model(images), answers)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * len(images)
    print(f"round {epoch + 1}/5  wrong by {total / len(train):.4f}")

model.eval()
right = 0
with torch.no_grad():
    for images, answers in test_bites:
        guesses = model(images.to(device)).argmax(dim=1)
        right += (guesses == answers.to(device)).sum().item()
print(f"{right / len(test):.2%} right")

torch.save(model.state_dict(), "digits.pt")
```

```
round 1/5  wrong by 0.2993
round 2/5  wrong by 0.1233
round 3/5  wrong by 0.0832
round 4/5  wrong by 0.0624
round 5/5  wrong by 0.0493
97.49% right
```

Same brain, same result (the luck differs, so the last digits do too). Three times more lines: in PyTorch, **you write the loop**. Everything `be_wrong_less` did for you is there, in the open, and you already know each piece:

| In the PyTorch code | What it is | Where you built it |
|---|---|---|
| `DataLoader(train, batch_size=32, shuffle=True)` | shuffled bites | chapters 3 and 5 |
| `nn.Linear(784, 128), nn.ReLU()` | 128 neurons, then `ignore_negatives` | chapter 2 |
| `nn.CrossEntropyLoss()` | the judge, chosen for you by `one_of` | chapters 3 and 4 |
| `torch.optim.Adam(..., lr=0.001)` | the smart step, `step=0.001` | chapter 3 |
| `model(images)` | thinking, forward | chapter 4 |
| `optimizer.zero_grad()` | `forget_blame()` | chapter 1 |
| `loss.backward()` | `find_who_to_blame()` | chapter 1 |
| `optimizer.step()` | one step against the blame | chapter 3 |
| `model.train()` / `model.eval()` | `forget_on_purpose` only while learning | chapters 4 and 6 |
| `torch.no_grad()` | `no_blame()`: guessing keeps no blame | chapter 1 |
| `.argmax(dim=1)` | `guess`: the biggest score wins | chapter 4 |
| `.to(device)` | `sb.run_on("gpu")` | chapter 14 |
| `torch.save(model.state_dict(), ...)` | `bro.keep(...)` | chapter 7 |

## The dictionary

The names you know, and theirs. Most of them were already the "serious names" at the top of each chapter.

| smolbrain | PyTorch |
|---|---|
| `sb.numbers(...)` | `torch.tensor(...)` |
| `blame_me=True` | `requires_grad=True` |
| `x.blame` | `x.grad` |
| `x.find_who_to_blame()` | `x.backward()` |
| `sb.Brain(...)` + `thinks_with(...)` | `nn.Sequential(...)`, or your own `nn.Module` |
| `sb.neurons(128)` | `nn.Linear(inputs, 128)` (it wants the inputs) |
| `sb.pattern_finder(32, size=3)` | `nn.Conv2d(colors, 32, kernel_size=3)` |
| `sb.shrink(2)` | `nn.MaxPool2d(2)` |
| `sb.flatten()` | `nn.Flatten()` |
| `sb.word_to_numbers(64)` | `nn.Embedding(pieces, 64)` |
| `sb.remembers_order(64)` | `nn.GRU(inputs, 64)` |
| `sb.pay_attention(heads=4)` | `nn.MultiheadAttention(size, 4)` |
| `sb.keep_it_steady()` | `nn.LayerNorm(size)` (`nn.RMSNorm` with `center=False`) |
| `bro.forget_on_purpose(0.2)` | `nn.Dropout(0.2)` |
| `sb.ignore_negatives`, `sb.squash01`, `sb.into_percentages` | `nn.ReLU`, `torch.sigmoid`, `torch.softmax` |
| `bro.answers(sb.one_of(10))` | `nn.Linear(..., 10)` + `nn.CrossEntropyLoss()` |
| `bro.answers(sb.yes_or_no())` | `nn.Linear(..., 1)` + `nn.BCEWithLogitsLoss()` |
| `bro.answers(sb.a_number())` | `nn.Linear(..., 1)` + `nn.MSELoss()` |
| `bro.learns_like("adam")` | `torch.optim.Adam(model.parameters())` |
| `bro.be_wrong_less(...)` | your loop (or `Trainer.fit` in PyTorch Lightning) |
| `bro.prove_it(test)` | your loop, in `model.eval()` and `torch.no_grad()` |
| `sb.same_luck(0)` | `torch.manual_seed(0)` |
| `bro.keep(...)` / `sb.open(...)` | `torch.save(model.state_dict(), ...)` / `model.load_state_dict(torch.load(...))` |
| `sb.run_on("gpu")` | `model.to("cuda")`, and the same for every bite |
| `sb.summon("smollm2-135m")` | `AutoModelForCausalLM.from_pretrained(...)` (Hugging Face) |
| `blabber.learn_a_bit_more(...)` | LoRA with the `peft` library |
| `bro.squeeze(8)` / `bro.squeeze(4)` | `torch.ao.quantization`, or `bitsandbytes` for language models |

## Traps when you switch

Things smolbrain did for you, that PyTorch leaves to you. Each one has bitten someone.

- **The judge wants raw scores.** `nn.CrossEntropyLoss` does `into_percentages` itself. Don't put a softmax at the end of the model, or it is applied twice and learning slows down.
- **Blame adds up.** As in chapter 1, `backward()` adds to the blame already there. Forget `optimizer.zero_grad()` and every step carries the blame of all the steps before it.
- **`model.train()` and `model.eval()`.** Dropout and some normalizations behave differently while learning and while testing. smolbrain switches on its own; PyTorch switches when you say so.
- **`torch.no_grad()` to guess.** Without it, PyTorch keeps everything it needs to blame, for nothing: more memory, more time.
- **Images are the other way round.** PyTorch wants (examples, colors, height, width); smolbrain (examples, height, width, maps). `x.permute(0, 3, 1, 2)` turns one into the other.
- **Tables are the other way round too.** `nn.Linear` keeps its weights as (neurons, inputs); smolbrain as (inputs, neurons). Flip them to move a brain over (next section).
- **One place for everything.** The model and every bite must be on the same device: `.to(device)` on both, or PyTorch stops. smolbrain's rule was the same (chapter 14), you just said it once.
- **No step chosen for you.** PyTorch has no default learning rate: `lr=0.001` for Adam is a good start.

## Taking your brain along

A brain learned in smolbrain can move to PyTorch: its numbers are just tables. Here, `digits.smol` from above (`pip install smolbrain torch torchvision`):

```python
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

import smolbrain as sb

bro = sb.open("digits.smol")
learned = [layer for layer in bro.layers if hasattr(layer, "weights")] + [bro.answer_layer]

model = nn.Sequential(
    nn.Flatten(),
    nn.Linear(784, 128), nn.ReLU(),
    nn.Linear(128, 64), nn.ReLU(),
    nn.Linear(64, 10),
)
linears = [m for m in model if isinstance(m, nn.Linear)]
with torch.no_grad():
    for linear, layer in zip(linears, learned):
        # smolbrain keeps (inputs, neurons), PyTorch (neurons, inputs): flip it
        linear.weight.copy_(torch.tensor(layer.weights.tolist()).T)
        linear.bias.copy_(torch.tensor(layer.biases.tolist()))

test = datasets.MNIST("data", train=False, download=True, transform=transforms.ToTensor())
right = 0
with torch.no_grad():
    for images, answers in DataLoader(test, batch_size=1000):
        right += (model(images).argmax(dim=1) == answers).sum().item()
print(f"{right / len(test):.2%} right")
torch.save(model.state_dict(), "digits.pt")
```

```
97.78% right
```

9,778 out of 10,000: exactly what smolbrain said. Same numbers, same answers, another library.

## Language models: Hugging Face

For language models, PyTorch is usually used through Hugging Face's `transformers` (`pip install transformers`). `sb.summon("smollm2-135m")` downloads the very files it uses:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

name = "HuggingFaceTB/SmolLM2-135M-Instruct"
chopper = AutoTokenizer.from_pretrained(name)
model = AutoModelForCausalLM.from_pretrained(name)

pieces = chopper("Once upon a time, in a small village,", return_tensors="pt")
out = model.generate(**pieces, max_new_tokens=40, do_sample=False)
print(chopper.decode(out[0], skip_special_tokens=True))
```

```
Once upon a time, in a small village, there lived a wise old man named Thorne. Thorne was a master of the arcane arts, and he had spent his life studying the ancient lore of the universe. He was known for his
```

`bro.make_stuff_up("Once upon a time, in a small village,", weirdness=0, max_pieces=40)` writes exactly the same 40 pieces. Not by chance: smolbrain computes what `transformers` computes. The scores of every piece differ by less than 0.0001 ([the benchmarks](https://github.com/JonGaius/smolbrain/tree/main/benchmarks)).

The rest maps too: `weirdness` is `temperature` (with `do_sample=True`), the chopper is the tokenizer, `learn_a_bit_more` is LoRA with the `peft` library, `squeeze(4)` is 4-bit loading with `bitsandbytes` (on an NVIDIA card).

## Where to go next

- **PyTorch, [Learn the Basics](https://pytorch.org/tutorials/beginner/basics/intro.html).** Tensors, data, models, the loop, saving: the same order as this book, with the real names.
- **Hugging Face, [the LLM course](https://huggingface.co/learn/llm-course).** Tokenizers, `transformers`, teaching a model a bit more, sharing it.
- **[PyTorch Lightning](https://lightning.ai/docs/pytorch/stable/)**, if you miss `be_wrong_less`: `Trainer.fit` writes the loop for you, on any number of cards.

And keep this book open next to them. When something in PyTorch looks like magic, it isn't: find the chapter where you built it.

## Recap

- smolbrain is for learning. For a serious project, use PyTorch: faster, bigger, kept by many.
- Nothing is lost: PyTorch does what you built. The names change, and **the loop is yours to write**: `zero_grad`, `backward`, `step`.
- Watch the traps: raw scores for the judge, `zero_grad`, `train`/`eval`, `no_grad`, images and tables the other way round, one device for everything.
- A smolbrain brain moves to PyTorch by copying its tables (flipped), and keeps exactly its score.
- For language models, Hugging Face `transformers`: same files, same numbers, same words.
