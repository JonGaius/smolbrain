# 9. Doing more with less

**Serious names:** quantization (8 and 4 bits), mixed precision, memory budget.

smolbrain is made for computers like yours: no big graphics card, a few gigabytes of memory, other programs open at the same time. Until now, we never asked how much a brain costs. The digits brains of chapter 8 learned without trouble. A bigger brain, or bigger images, and the computer starts to struggle, then gives up.

This chapter is about the bill: how much memory a brain needs, **before** it starts learning, and how to make it smaller.

**You will learn:**

- how to ask what your computer has;
- how to know how much memory learning will take, line by line, before it starts;
- why small bites save memory, and how to keep the steps of big bites anyway;
- how to **squeeze** a brain that has learned: 4 times smaller, with the same answers;
- why smolbrain doesn't learn with smaller numbers (yet).

We start from the digits, as in chapter 8:

```python
import smolbrain as sb

digits = sb.datasets.digits()
sb.same_luck(0)
learning, later = sb.split(digits, keep_for_later=0.2)
```

## What do I have?

First, the computer:

```python
sb.what_can_i_afford()
```

```
this computer (macOS):
  memory:     16.0 GB, 6.8 GB free right now
  processor:  4 cores
  graphics card: not used (unless sb.run_on("gpu"))
```

Yours will say something else, of course. The number that matters is the **free** memory: what's left once the system and your other programs took their share. It changes all the time. Close your browser, and it goes up.

The graphics card is not used: smolbrain computes with the processor, through NumPy. Chapter 14 makes the processor faster, and says when a graphics card is worth it.

## What does learning cost?

Now the flat brain of chapter 6. `bro.budget()` counts what learning will take, without learning anything:

```python
flat = sb.Brain("digits")
flat.thinks_with(sb.flatten(), 128)
flat.here_is_stuff(learning)
flat.budget()
```

```
brain "digits": memory needed to learn, in bites of 32

  its numbers          101,770 numbers           397.5 KB
  their blame          one per number            397.5 KB
  smart_steps' memory  2 per number              795.1 KB
  one step             working it out              1.9 MB
  one bite of 32       thinking, then blaming    199.5 KB
  the data             48,000 examples           143.7 MB
  total                                          147.4 MB

it fits: 2% of the 6.5 GB free on this computer.
```

(6.5 GB free, not 6.8 GB anymore: loading the digits took some.)

Each line is something that sits in memory while the brain learns:

- **its numbers**: 101,770 numbers of 4 bytes each (a `float32`, from chapter 1). 407,080 bytes, so 397.5 KB (a KB is 1,024 bytes).
- **their blame**: `find_who_to_blame()` gives each number its blame, a number too. Same size again.
- **smart_steps' memory**: `smart_steps` (chapter 3) remembers 2 more numbers for each one: where it was going, and how jumpy it was. `plain_steps` remembers only 1.
- **one step**: working out a step needs a few numbers for a moment, one layer at a time. The biggest layer counts.
- **one bite**: while the brain thinks about a bite of 32 examples, it keeps every number it computes, because `find_who_to_blame()` will need them. Then each of them gets its blame.
- **the data**: the 48,000 images, waiting their turn. 48,000 x 784 pixels x 4 bytes.

Surprise: the brain is small. The **data** takes almost all the room. That's often the case with small brains: 143.7 MB of images, for 400 KB of brain.

## A brain that sees costs more

The brain that sees, from chapter 8, has 4 times fewer numbers:

```python
sb.same_luck(0)
bro = sb.Brain("digits that see")
bro.thinks_with(
    sb.pattern_finder(8),
    sb.shrink(2),
    sb.pattern_finder(16),
    sb.shrink(2),
    sb.flatten(),
    64,
)
bro.here_is_stuff(learning)
bro.budget()
```

```
brain "digits that see": memory needed to learn, in bites of 32

  its numbers          27,562 numbers            107.7 KB
  their blame          one per number            107.7 KB
  smart_steps' memory  2 per number              215.3 KB
  one step             working it out            500.0 KB
  one bite of 32       thinking, then blaming     17.3 MB
  the data             48,000 examples           143.7 MB
  total                                          161.9 MB

it fits: 2% of the 6.5 GB free on this computer.
```

Fewer numbers, but a bite 87 times more expensive: 17.3 MB instead of 199.5 KB. Why? Look at what it keeps for **one** image. The first pattern finder gives 8 maps of 26 x 26: 5,408 numbers. The flat brain kept 128 numbers in its first layer. Pattern finders use few weights, but make big maps, and every map is kept until the blame is shared.

So the size of a bite matters a lot. Ask for bites of 512:

```python
bro.budget(bite_size=512)
```

```
brain "digits that see": memory needed to learn, in bites of 512

  its numbers          27,562 numbers            107.7 KB
  their blame          one per number            107.7 KB
  smart_steps' memory  2 per number              215.3 KB
  one step             working it out            500.0 KB
  one bite of 512      thinking, then blaming    276.1 MB
  the data             48,000 examples           143.7 MB
  total                                          420.8 MB

it fits: 6% of the 6.5 GB free on this computer.
```

16 times bigger bites, 16 times more memory for the bite: 276.1 MB. Everything else stays the same. Here, it fits. With images of 224 x 224, like real photos, the same brain would need 64 times more per bite. That's where computers give up.

## Is it true?

A budget is only useful if it's right. Python can measure the memory a program really takes, with `tracemalloc`, which comes with Python. It counts every byte NumPy asks for, and remembers the highest point:

```python
import tracemalloc

tracemalloc.start()
bro.be_wrong_less(times=1, bite_size=512)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print(f"{peak / 1024**2:.1f} MB")
```

```
round 1/1  wrong by 0.3378
304.2 MB
```

The data was already loaded before `tracemalloc.start()`, so it's not in the 304.2 MB. Without the data, the budget said 420.8 - 143.7 = 277.1 MB. 304.2 MB measured: the budget is about 10% under. Close enough to decide if it fits, and that's its job. For bites of 32, it says 18.2 MB, and the measure gives 21.7 MB.

::: tip The budget found two leaks
While this chapter was written, the first measures were **10 times** higher than the budget: about 1 GB. The budget was right; smolbrain was wrong. Two things wasted memory:

- every calculation remembered how to share its blame with a little function, and that function remembered the calculation. A loop: Python frees such loops only now and then, so old bites piled up in memory. Now the function receives the calculation when it's called, and holds on to nothing.
- checking that the data had no missing values made two full copies of it. Now it adds everything up: a missing value makes the sum missing too, and only then smolbrain looks closer.

Both are fixed, and the budget is now within 10 to 20% of the truth. A good reason to count before you measure.
:::

## Pretend bigger bites

Smaller bites take less memory. But they also change the learning: each step follows a smaller sample of the data, so it's more jumpy. Sometimes you want the steps of big bites, without the memory.

The trick: eat 16 bites of 32, add up their blame, and take **one** step. That's exactly the step a bite of 512 would give, because the blame of a bite is the sum of the blame of its examples. Only one bite of 32 is in memory at a time.

```python
sb.same_luck(0)
small = sb.Brain("digits that see")
small.thinks_with(
    sb.pattern_finder(8),
    sb.shrink(2),
    sb.pattern_finder(16),
    sb.shrink(2),
    sb.flatten(),
    64,
)
small.here_is_stuff(learning)
small.pretend_bigger_bites(16)
small.budget()
```

```
brain "digits that see": memory needed to learn, in bites of 32, 16 per step (it feels like 512)

  its numbers          27,562 numbers            107.7 KB
  their blame          one per number            107.7 KB
  smart_steps' memory  2 per number              215.3 KB
  one step             working it out            500.0 KB
  one bite of 32       thinking, then blaming     17.3 MB
  the data             48,000 examples           143.7 MB
  total                                          161.9 MB

it fits: 2% of the 6.5 GB free on this computer.
```

Now learn, measured like before:

```python
tracemalloc.start()
small.be_wrong_less(times=1, bite_size=32)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print(f"{peak / 1024**2:.1f} MB")
bro.prove_it(later)
small.prove_it(later)
```

```
round 1/1  wrong by 0.3379
21.7 MB
right 11,625 times out of 12,000: 96.9%
(always answering 1 would be right 11.1% of the time)
right 11,622 times out of 12,000: 96.9%
(always answering 1 would be right 11.1% of the time)
```

Almost the same loss (0.3379 instead of 0.3378), the same 96.9%, and 14 times less memory: 21.7 MB instead of 304.2 MB. The small differences come from rounding: adding 16 blames, then dividing, doesn't round exactly like adding 512 at once.

The price is time. Many small bites are slower than one big one: NumPy is fastest on big tables. On my computer, about 55 seconds instead of 40 for this round.

`bro.why()` remembers it: "it takes one step every 16 bites (pretend_bigger_bites): you said so."

## Squeezing a brain

Learning is over. Now the brain only has to answer, maybe on a small computer, or sent by email. Take a flat brain that learned, as in chapter 6. `bro.weigh()` (chapter 7) says what it weighs:

```python
sb.same_luck(0)
flat = sb.Brain("digits")
flat.thinks_with(sb.flatten(), 128)
flat.here_is_stuff(learning)
flat.be_wrong_less(times=3, quiet=True)
flat.prove_it(later)
flat.weigh()
```

```
right 11,457 times out of 12,000: 95.5%
(always answering 1 would be right 11.1% of the time)
brain "digits": 101,770 numbers
  in memory: 397.5 KB (4 bytes per number: float32)
  on disk:   not kept yet. bro.keep("digits.smol") keeps it
```

Each weight is a `float32`: 32 bits, very precise, like 0.12345678. The brain doesn't need that much precision. If each weight is a bit rounded, its answers barely change. So once it has learned, its weights can be **squeezed** into fewer bits:

- **16 bits**: the same kind of number (a `float16`), less precise. Half the room.
- **8 bits**: each weight becomes a whole number from -127 to 127. To turn it back, each neuron keeps one **scale**: weight ≈ whole number x scale. The scale is chosen so that the biggest weight of the neuron becomes 127. A quarter of the room.

Keep a copy first, because squeezing can't be undone:

```python
flat.keep("digits")
flat.squeeze(8)
flat.prove_it(later)
flat.weigh()
```

```
kept brain "digits" in digits.smol: 101,770 numbers, 399.2 KB.
brain "digits" squeezed to 8 bits: 397.5 KB -> 100.3 KB in memory.
right 11,459 times out of 12,000: 95.5%
(always answering 1 would be right 11.1% of the time)
brain "digits": 101,770 numbers
  in memory: 100.3 KB (weights squeezed to 8 bits)
  on disk:   399.2 KB (digits.smol)
```

4 times smaller, and still 95.5%: 2 more right answers, even, by luck. Rounding moved a few answers that were on the edge, some the right way. ("on disk" is the copy kept before squeezing.)

How does it think, with whole numbers? Just before each layer thinks, its weights are unpacked to `float32`: whole number x scale. Then the unpacked weights are thrown away. Memory stays small, and the calculations are the usual ones.

Only weights are squeezed, not biases: there are few of them, and small changes in them matter more.

Squeezed brains are kept squeezed:

```python
flat.keep("digits-8bits")
half = sb.open("digits")
half.squeeze(16)
half.prove_it(later)
half.keep("digits-16bits")
```

```
kept brain "digits" in digits-8bits.smol: 101,770 numbers, 102.3 KB.
brain "digits" squeezed to 16 bits: 397.5 KB -> 199.0 KB in memory.
right 11,457 times out of 12,000: 95.5%
(always answering 1 would be right 11.1% of the time)
kept brain "digits" in digits-16bits.smol: 101,770 numbers, 200.9 KB.
```

| file | weights | size | right on `later` |
|---|---|---|---|
| `digits.smol` | 32 bits | 399.2 KB | 95.5% |
| `digits-16bits.smol` | 16 bits | 200.9 KB | 95.5% |
| `digits-8bits.smol` | 8 bits | 102.3 KB | 95.5% |

For 16 bits, not a single answer changed.

A squeezed brain can answer, but not learn: its weights are rounded, and rounding has no blame.

```python
again = sb.open("digits-8bits")
again.be_wrong_less(times=1)
```

```
WrongThingError: brain "digits" is squeezed: it can answer, but not learn anymore. its weights are rounded, and rounding has no blame.
  try: learn first, then squeeze. keep a copy before squeezing: bro.keep(file), then bro.squeeze()
```

And `again.why()` remembers: "its weights were squeezed to 8 bits: 397.5 KB became 100.3 KB. it can answer, but not learn anymore."

## Fit in

Often, you don't care about bits. You have room for so much, and you want the brain to fit. `bro.fit_in()` squeezes just enough:

```python
small = sb.open("digits")
small.fit_in("150KB")
```

```
brain "digits" squeezed to 8 bits to fit in 150.0 KB: 397.5 KB -> 100.3 KB in memory.
```

16 bits would take 199.0 KB: too much. 8 bits fits. With room for 500KB, it would squeeze nothing and say so. And with too little:

```python
sb.open("digits").fit_in("50KB")
```

```
TooBigError: brain "digits" doesn't fit in 50.0 KB, even squeezed to 8 bits: it still takes 100.3 KB.
  try: a smaller brain: fewer neurons, or pattern finders and shrinks before them
```

## Why not learn with 16 bits?

If 16-bit numbers are good enough to answer, why not learn with them, and save half the memory from the start? Big libraries do exactly that, on graphics cards. Its serious name is *mixed precision*.

On the processor, with NumPy, it's a bad idea. Measure it:

```python
import time

for kind in ("float32", "float16"):
    a = sb.numbers(sb.random(1000, 1000).tolist(), dtype=kind)
    start = time.perf_counter()
    a @ a
    print(f"{kind}: {time.perf_counter() - start:.3f} seconds")
```

On my computer, `float32` took about 0.02 seconds, and `float16` about 12 seconds: **500 times slower**. Adding and multiplying number by number, about 30 times slower. Your numbers will differ, but not the order of magnitude.

Why? Processors compute `float32` directly, with special circuits, many numbers at once. Most of them have no circuits for `float16`: NumPy turns each number into a `float32`, computes, and turns it back. Graphics cards do have those circuits, so for them, 16 bits is both smaller and faster. That's for chapter 14.

So in smolbrain, for now: learn in 32 bits, squeeze afterwards.

::: tip Coming from PyTorch or Keras?
`bro.squeeze(8)` is post-training *quantization*: symmetric, int8, one scale per output channel (also `bro.quantize`). `bro.squeeze(16)` is like `model.half()`, but the brain still computes in `float32`. `bro.pretend_bigger_bites(4)` is *gradient accumulation* (also `bro.gradient_accumulation`). `bro.budget()` (also `bro.estimate_memory`) has no direct equivalent: PyTorch tells you about memory when it runs out. `sb.what_can_i_afford()` is also `sb.system_info()`.
:::

## Under the hood

- [`efficiency/budget.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/efficiency/budget.py): to know what a bite costs, smolbrain pushes **one** example of zeros through the brain, as when learning, and counts every number made on the way. Then it multiplies by the bite size, and by 3: each number kept, its blame, and the calculations in between. The 3, and the 5 numbers per weight for a step of `smart_steps`, were measured with `tracemalloc`.
- [`efficiency/quantization.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/efficiency/quantization.py): `Squeezed` is a kind of `Numbers` that keeps its numbers packed. Reading `.data` unpacks them. The rest of smolbrain doesn't know the difference.
- [`hardware/system.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/hardware/system.py): free memory is asked to the system: `/proc/meminfo` on Linux, `vm_stat` on macOS, and a function of Windows itself on Windows.
- [`training/trainer.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/trainer.py): `pretend_bigger_bites` is a few lines. The blame is forgotten once per group of bites, not once per bite. Each bite's loss is multiplied by its share of the group before blaming, so that the sum is the blame of one big bite.
- [`core/tensor.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/core/tensor.py): the blame functions now receive their calculation, `backward(out)`, instead of remembering it. That's the first leak.

## Try it

**1.** The flat brain squeezed to 8 bits takes 100.3 KB. Find it by hand. Its layers: 784 inputs to 128 neurons, then 128 to 10.

::: details Answer
The weights: 784 x 128 + 128 x 10 = 101,632 weights, 1 byte each: 101,632 bytes. The scales: one per neuron, 128 + 10 = 138 scales, in `float32`: 552 bytes. The biases are not squeezed: 138 biases x 4 bytes = 552 bytes. Total: 101,632 + 552 + 552 = 102,736 bytes, and 102,736 / 1,024 = **100.3 KB**.

Almost all of it is the weights. The scales cost a little room, but they let each neuron keep its own range.
:::

**2.** The flat brain needs 199.5 KB for a bite of 32. How much for a bite of 4,096? Guess first, then ask `flat.budget(bite_size=4096)`.

::: details Answer
4,096 is 128 times 32, so 128 x 199.5 KB = 24.9 MB:

```
brain "digits": memory needed to learn, in bites of 4096

  its numbers          101,770 numbers           397.5 KB
  their blame          one per number            397.5 KB
  smart_steps' memory  2 per number              795.1 KB
  one step             working it out              1.9 MB
  one bite of 4096     thinking, then blaming     24.9 MB
  the data             48,000 examples           143.7 MB
  total                                          172.1 MB

it fits: 2% of the 7.2 GB free on this computer.
```

Still small next to the data. For a flat brain, the bite size barely matters. For a brain that sees, it matters a lot.
:::

**3.** Squeeze the brain that sees to 8 bits, after learning 3 rounds. How small is it, and is it still right as often?

::: details Answer
```python
sb.same_luck(0)
seeing = sb.Brain("digits that see")
seeing.thinks_with(
    sb.pattern_finder(8),
    sb.shrink(2),
    sb.pattern_finder(16),
    sb.shrink(2),
    sb.flatten(),
    64,
)
seeing.here_is_stuff(learning)
seeing.be_wrong_less(times=3, quiet=True)
seeing.prove_it(later)
seeing.squeeze(8)
seeing.prove_it(later)
```

```
right 11,705 times out of 12,000: 97.5%
(always answering 1 would be right 11.1% of the time)
brain "digits that see" squeezed to 8 bits: 107.7 KB -> 27.6 KB in memory.
right 11,701 times out of 12,000: 97.5%
(always answering 1 would be right 11.1% of the time)
```

27.6 KB, and 4 answers changed out of 12,000. A brain that reads digits better than the flat one, in less room than this page.
:::

## Recap

- `sb.what_can_i_afford()` says what the computer has: memory, free memory, cores.
- `bro.budget(data)` counts the memory learning will take, line by line, before it starts: the numbers, their blame, the steps' memory, one step, one bite, the data. It says if it fits.
- A brain that sees has few weights but big maps: its bites are expensive. Smaller bites, less memory.
- `bro.pretend_bigger_bites(16)` takes one step every 16 bites: the steps of big bites, the memory of a small one. A bit slower.
- `bro.squeeze(8)` keeps each weight in 1 byte instead of 4, with one scale per neuron: 4 times smaller, the same answers. `bro.squeeze(16)`: 2 times smaller. A squeezed brain answers, but doesn't learn.
- `bro.fit_in("150KB")` squeezes just enough.
- On the processor, 16-bit numbers are hundreds of times slower to compute with. Learn in 32 bits, squeeze afterwards.

**Next:** in chapter 10, the brain learns to **pay attention**: words become numbers, and each word looks at the others to know what it means. The first step toward a brain that writes.
