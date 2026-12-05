# 7. Keeping a brain around

**Serious names:** saving and loading models, checkpoints.

The digits brain takes about 20 seconds to train. Close Python, and it's gone: the 101,770 numbers it found, the rounds, everything. Next time, you start again from random numbers.

For a small brain, that's annoying. For a big one, it's unthinkable: the brains behind chatbots train for months, on thousands of computers. Nobody trains them again each morning. They're trained once, **kept** in a file, and that file is opened again and again, by millions of people.

This chapter is about that file.

**You will learn:**

- how to keep a brain in a `.smol` file, and open it again;
- what's inside the file, byte by byte;
- why some brain files are dangerous to open, and why `.smol` files are not;
- how much room a brain takes, with `weigh`;
- how to keep learning tomorrow from where you stopped today;
- how to keep the numbers of a layer you wrote yourself.

We start from the digits brain of chapters 5 and 6:

```python
import smolbrain as sb

digits = sb.datasets.digits()
sb.same_luck(0)
learning, later = sb.split(digits, keep_for_later=0.2)

bro = sb.Brain("digits")
bro.thinks_with(sb.flatten(), 128)
bro.here_is_stuff(learning)
bro.be_wrong_less(times=3)
```

## Keep it

```python
bro.keep("digits")
```

```
kept brain "digits" in digits.smol: 101,770 numbers, 399.1 KB.
```

That's it. A file called `digits.smol` is now in your folder. (Without an extension, `.smol` is added for you.)

## Open it

Tomorrow, in a new Python, without training anything:

```python
import smolbrain as sb

bro = sb.open("digits.smol")
bro   # Brain("digits": looks at 28 x 28 images, 2 layers, answers one of 10 choices)
```

It's the same brain. Same layers, same numbers, same answers:

```python
later = ...   # the same 12,000 digits kept for later, as above
bro.guess(later.example(10))   # 6
bro.prove_it(later)
```

```
right 11,448 times out of 12,000: 95.4%
(always answering 1 would be right 11.1% of the time)
```

95.4%, exactly as before. Not one number changed on the way.

## What's in the file?

A computer file is a long line of **bytes**: whole numbers from 0 to 255. Python can show the first ones:

```python
open("digits.smol", "rb").read(120)
```

```
b'0\x06\x00\x00\x00\x00\x00\x00{"layers.1.weights": {"dtype": "F32", "shape": [784, 128], "data_offsets": [0, 401408]}, "layers.1.biases": {"dt'
```

(`"rb"` means "read bytes". `\x06` is how Python writes a byte it can't show as a letter: here, the byte 6.)

A `.smol` file has three parts, one after the other:

1. **8 bytes that say how long part 2 is.** Here: `0`, `\x06`, then zeros. The byte `0` is the letter "0", which is byte 48. So the length is 48 + 6 × 256 = **1,584** bytes. (Like reading "48" as 4 tens and 8 ones, but each place is worth 256 times the one before, and the smallest comes first.)
2. **A description, in words**: 1,584 bytes of text. For each group of numbers: its name (`layers.1.weights`), its kind (`F32`, numbers of 32 bits), its shape (`[784, 128]`), and where it is in part 3. It also holds the brain's **recipe**: its name, what it looks at, its layers, what it answers, its settings, its history and its diary.
3. **The numbers themselves**: 101,770 numbers of 4 bytes each, packed one after the other, with nothing in between.

To open a brain, smolbrain reads the recipe and builds an **empty** brain: a flatten, then 128 neurons, then 10 for the answers. Then it pours the numbers into it, at the places the description says. A brain is its shape plus its numbers: the file keeps both.

## A file that can't bite

Many Python libraries keep their brains with Python's own tool, `pickle`. It's convenient: it can keep *anything*. That's the problem. A pickle file can hold **code**, and opening it runs that code. Someone can share a "brain" that, when you open it, reads your files or installs something nasty. That really happens: brains shared online have been caught doing it.

A `.smol` file holds only two things: numbers, and words. smolbrain reads the words as words, and the numbers as numbers. Nothing in the file is ever run. Opening a `.smol` file from a stranger is as safe as opening a photo.

That's also why a `.smol` file can't keep everything. A layer you wrote yourself is code (chapter 3): it can't go in a file. More on that below.

::: tip A `.smol` file is a safetensors file
The format of a `.smol` file isn't new: it's **safetensors**, made by Hugging Face for exactly this reason, and used for most brains shared online today. smolbrain only adds the recipe and a fingerprint inside the description. So other tools can open a `.smol` file and find its numbers, and `sb.open_numbers` can read their files too.
:::

## How heavy is it?

```python
bro.weigh()
```

```
brain "digits": 101,770 numbers
  in memory: 397.5 KB (4 bytes per number: float32)
  on disk:   399.1 KB (digits.smol)
```

Where does 101,770 come from? The 128 neurons each have a weight for each of the 784 pixels, plus a bias: 784 × 128 + 128 = 100,480. The 10 answer neurons each have a weight for each of the 128 neurons, plus a bias: 128 × 10 + 10 = 1,290. Together: 101,770.

Each number is a `float32`: 32 bits, so 4 bytes. 101,770 × 4 = 407,080 bytes, which is 397.5 KB (a kilobyte, KB, is 1,024 bytes). The file is a bit bigger, because of its description.

A brain's size is simple: **how many numbers, times the bytes per number**. A chatbot with 7 billion numbers, at 4 bytes each, needs 28 billion bytes: 26 GB, more than most laptops have. In chapter 9, we'll make numbers smaller, 2 bytes or even half a byte each, to fit big brains in small computers.

## When something goes wrong

A typo in the name:

```python
sb.open("digts.smol")
```

```
NotFoundError: there is no file "digts.smol". did you mean "digits.smol"?
  try: files are looked for from the folder /home/you/projects
```

A file damaged on the way (a download cut in the middle, a bad USB stick):

```
BadFileError: "broken.smol" is damaged: its numbers don't match the fingerprint written when it was kept.
  try: get the file again, or keep the brain again with bro.keep()
```

How does it know? When it keeps a brain, smolbrain computes a **fingerprint** of the numbers (SHA-256, the same kind as for the downloads in chapter 5) and writes it in the description. When it opens the file, it computes the fingerprint again. If a single bit changed, the two fingerprints are completely different. A damaged brain doesn't answer nonsense quietly: it refuses to open.

## Learning more, later

An opened brain can learn more. But the data isn't in the file: only the brain is. Give it the data again:

```python
bro = sb.open("digits.smol")
bro.here_is_stuff(learning)
bro.be_wrong_less(times=1)
```

```
round 1/1  wrong by 0.1437
```

```python
bro.history   # History(4 rounds: wrong by 0.2505 at first, 0.1437 at the end)
bro.keep("digits")
```

```
kept brain "digits" in digits.smol: 101,770 numbers, 399.2 KB.
```

The history was kept too: the brain knows it has now done 4 rounds. And `why()` remembers where it comes from:

```python
bro.why()
```

```
brain "digits": what it decided, and why

- it looks at 28 x 28 images: the digits data says so.
- it answers one of 10 choices: the digits data says so.
- its last layer has 10 neurons without activation: that's what one of 10 choices needs.
- it's judged by surprise: the right judge for one of 10 choices.
- it learns like smart_steps: the default.
- it learns in bites of 32: 48,000 examples are more than 1,000, too many to learn from all at once.
- it trained 4 rounds: wrong by 0.2505 at first, 0.1437 at the end.
- on 12,000 examples, it was right 95.4% of the time.
- it was opened from digits.smol, kept with smolbrain 0.0.1.
```

Keeping again replaces the old file. smolbrain first writes the new file next to the old one, then swaps them: if your computer crashes halfway, the old brain is still there, whole.

This is how long trainings are done: train for a while, keep, and start again from the file if anything goes wrong. Its serious name is a **checkpoint**, like in a video game.

## Your own layers

In chapter 3, we wrote a brain by hand:

```python
class XorBrain(sb.Layer):
    def __init__(self):
        self.hidden = sb.neurons(8, inputs=2)
        self.answer = sb.neurons(1, inputs=8, then=sb.squash01)

    def think(self, x):
        return self.answer(self.hidden(x))
```

`think` is code, so a file can't hold it. `bro.keep` says so:

```
WrongThingError: bro.keep() knows smolbrain's own layers, not XorBrain: a file holds numbers and words, and XorBrain is code.
  try: sb.keep_numbers(bro, file) keeps only the numbers. next time, build the brain in code, then sb.open_numbers(bro, file)
```

So you keep the code in your `.py` file, as usual, and only the numbers in a `.smol` file:

```python
sb.same_luck(0)
x = sb.numbers([[0, 0], [0, 1], [1, 0], [1, 1]])
target = sb.numbers([[0], [1], [1], [0]])

brain = XorBrain()
sb.be_wrong_less(brain, x, target, times=300, quiet=True)
sb.keep_numbers(brain, "xor")
```

```
kept the numbers of XorBrain in xor.smol: 33 numbers, 740 bytes.
```

Later, build a new `XorBrain`: its numbers are random, and its answers are nonsense. Then pour the kept numbers in:

```python
fresh = XorBrain()
sb.open_numbers(fresh, "xor")
fresh(x)   # about [[0.07], [0.94], [0.96], [0.04]]
```

XOR again. How does it know where each number goes? By name. `brain.what_it_knows()` lists every number of a layer, named after where it lives:

```python
list(brain.what_it_knows())   # ['hidden.weights', 'hidden.biases', 'answer.weights', 'answer.biases']
```

`sb.open_numbers` puts each number back under the same name. That's why the new brain must be built the same way: if `hidden` had 16 neurons instead of 8, the shapes wouldn't match, and smolbrain would say so.

## What isn't kept

- **The data.** A `.smol` file holds a brain, not its examples. Use `here_is_stuff` again to learn more.
- **Your own functions.** A judge or a way of learning you wrote yourself can't go in a file. `bro.keep` keeps the rest, and warns you with a `NotKeptWarning`: after opening, call `bro.judged_by(...)` again before learning more.
- **Your own layers.** See above: `sb.keep_numbers` and `sb.open_numbers`.

::: tip Coming from PyTorch or Keras?
`bro.keep(file)` is `model.save(file)` (also `bro.save`), and `sb.open(file)` is `keras.models.load_model` (also `sb.load`). `bro.weigh()` is also `bro.size()`. For your own layers, `sb.keep_numbers(layer, file)` is `torch.save(model.state_dict(), file)` (also `sb.save_weights`), and `sb.open_numbers(layer, file)` is `model.load_state_dict(torch.load(file))` (also `sb.load_weights`). `layer.what_it_knows()` is the `state_dict()` (also `layer.state_dict`), and `layer.remember(...)` is `load_state_dict` (also `layer.load_state_dict`). And `.smol` files are safetensors files.
:::

::: warning `sb.open` is not Python's `open`
`sb.open("digits.smol")` opens a brain. Python's own `open("notes.txt")` opens any file, as above. With `import smolbrain as sb`, there's no confusion: one has `sb.` in front.
:::

## Under the hood

The code is in two places:

- [`storage/serialization.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/storage/serialization.py): the file format, and nothing else. `write_smol` turns each group of numbers into bytes, writes the description as JSON (the most common way to write data as text), and adds the fingerprint. `read_smol` does the opposite, and checks everything it can: the length, the description, the shapes, the fingerprint. Anything strange is a `BadFileError`, never a crash in the middle of NumPy.
- [`brain/keeping.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/keeping.py): the recipe. Each kind of layer becomes a few words (`{"kind": "neurons", "count": 128, "then": "ignore_negatives"}`), and back. Activations are kept by name: only smolbrain's own can be found again.
- [`layers/base.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/base.py): `what_it_knows()` walks through a layer's attributes, like `learnable()` in chapter 2, and names each number after the path to it. It also finds numbers that aren't learned by blame, like `make_it_fair`'s averages: those must be kept too. `remember()` walks the same paths to put them back.

## Try it

**1.** Keep the flowers brain of chapter 5 (`sb.make_it_fair()`, then 16 neurons, 100 rounds). Open it, and check that it gives the same guesses on the flowers kept for later. Then weigh it. Why is the file almost 8 times bigger than the numbers?

::: details Answer
```python
flowers = sb.datasets.flowers()
sb.same_luck(0)
learning, later = sb.split(flowers, keep_for_later=0.2)
bro = sb.Brain("flowers")
bro.thinks_with(sb.make_it_fair(), 16)
bro.be_wrong_less(learning, times=100, quiet=True)
bro.keep("flowers")

again = sb.open("flowers")
again.guess(later) == bro.guess(later)   # True
bro.weigh()
```

```
brain "flowers": 139 numbers
  in memory: 556 bytes (4 bytes per number: float32)
  on disk:   4.3 KB (flowers.smol)
```

139 numbers take only 556 bytes. But the description is the same size for a small brain as for a big one: the names and shapes of the numbers, the recipe, the history of 100 rounds, the diary. For the flowers, the words weigh more than the numbers. For the digits, they're less than 1% of the file. (And 139, not 131 as `show_me_inside` says: `make_it_fair` keeps an average and a spread for each of the 4 columns. They aren't learned by blame, but they're kept.)
:::

**2.** Read the recipe of `digits.smol` yourself, with Python only, without smolbrain.

::: details Answer
```python
import json

with open("digits.smol", "rb") as file:
    length = int.from_bytes(file.read(8), "little")
    description = json.loads(file.read(length))

recipe = json.loads(description["__metadata__"]["smolbrain"])
recipe["brain"]["layers"]    # [{'kind': 'flatten'}, {'kind': 'neurons', 'count': 128, 'then': 'ignore_negatives'}]
recipe["brain"]["answers"]   # {'kind': 'one_of', 'choices': [10]}
recipe["made_with"]          # 'smolbrain 0.0.1'
```

`int.from_bytes(..., "little")` reads part 1: "little" means the smallest byte comes first. Then `json.loads` turns the description into Python dictionaries. Everything a brain file says can be read by anyone, with a few lines. That's a good sign for a file format.
:::

**3.** Damage a brain on purpose: change one byte at the end of `digits.smol` and open it. Then change one byte in the description instead. What does smolbrain say each time?

::: details Answer
```python
raw = bytearray(open("digits.smol", "rb").read())
raw[-1] ^= 1   # flip the last bit of the last byte
open("broken.smol", "wb").write(raw)
sb.open("broken.smol")   # BadFileError: "broken.smol" is damaged: its numbers don't match the fingerprint...
```

One bit out of more than 3 million, and the fingerprint doesn't match. If you change a byte in the description instead, it depends where: a broken description gives `is not a .smol file`, a changed shape gives `the description of "..." doesn't match its numbers`. And if you change the fingerprint itself? The numbers don't match it anymore either. There's no way to damage a `.smol` file without smolbrain noticing (except on purpose, by someone who recomputes the fingerprint: a fingerprint catches accidents, not liars).
:::

## Recap

- `bro.keep("digits")` writes the brain to `digits.smol`. `sb.open("digits.smol")` brings it back, ready to guess or to learn more.
- A `.smol` file is a description in words (the recipe, the names and shapes of the numbers) followed by the raw numbers. It's a safetensors file.
- Opening a `.smol` file never runs code. A file that can hold code, like a pickle, can hold a trap.
- `bro.weigh()`: how many numbers, and how much room. Size = numbers × bytes per number.
- The data and your own functions aren't kept. For your own layers: `sb.keep_numbers(layer, file)` and `sb.open_numbers(layer, file)`.

**Next:** in chapter 8, the brain learns to **see**. Instead of looking at 784 pixels one by one, it looks at small patches, like an eye: lines, curves, then shapes.
