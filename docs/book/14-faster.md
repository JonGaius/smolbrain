# 14. Faster

**Serious names:** native kernels (C), backends, CPU inference speed.

Chapter 12 ended on a slow note: a brain squeezed to 4 bits took 14 seconds to answer one question. Every chapter since chapter 1 has run on NumPy, and NumPy has been good to us. Here, for the first time, it isn't enough.

In this chapter we find out exactly where the time goes, and we fix it the way real libraries do: with a few lines of C, for that one spot and nothing else. Then we check that the answers haven't changed, to the last word.

**You will learn:**

- how to find where a program spends its time, before changing anything;
- why NumPy is fast, and the one thing it can't do fast;
- how smolbrain compiles a C file on your machine, and calls it from Python;
- when C is faster than NumPy, and when it isn't;
- when a graphics card is worth it, and how smolbrain uses one.

## Where the time goes

A brain squeezed to 4 bits keeps two numbers per byte, as whole numbers from -7 to 7, with a scale for each group of 32 (chapter 12). NumPy can't multiply that: it multiplies `float32` numbers. So before each multiplication, smolbrain **unpacks** the table: every byte becomes two `float32` numbers, times their scale.

For one table of SmolLM2, 576 rows and 1,536 neurons, that's 884,736 numbers to unpack. Then the multiplication itself. Which part is slow?

```python
import time
import smolbrain as sb
from smolbrain.efficiency import squeeze_numbers

def median_ms(f, n=30):
    times = []
    for _ in range(n):
        t = time.perf_counter(); f(); times.append(time.perf_counter() - t)
    return sorted(times)[n // 2] * 1000

sb.same_luck(0)
table = squeeze_numbers(sb.randn(576, 1536), 4)   # one table of SmolLM2, in 4 bits
x = sb.randn(1, 576)                               # one piece of text
unpacked = table.data
print(f"unpack and multiply: {median_ms(lambda: x @ table):.2f} ms")
print(f"unpack only:         {median_ms(lambda: table.data):.2f} ms")
print(f"multiply only:       {median_ms(lambda: x.data @ unpacked):.2f} ms")
```

```
unpack and multiply: 14.47 ms
unpack only:         10.16 ms
multiply only:       0.12 ms
```

The multiplication takes a tenth of a millisecond. Unpacking takes a hundred times longer, and the rest is spent making room for the unpacked table and filling it. When a brain writes, it does this for every table, at every piece of text: 99% of the time goes into getting the numbers ready, 1% into using them.

(`median_ms` runs a function 30 times and keeps the middle time: the first runs are often slower, and other programs sometimes get in the way.)

Measure before you change anything. Guessing is how people spend a week making the fast part faster.

## Why NumPy can't do it

NumPy is fast because each of its operations is a loop in C, over a whole table at once: `a * b` is one loop, `a @ b` is a carefully tuned one (it's called BLAS, and it's decades of work). Python only says *which* loop to run.

Unpacking is a few of those loops: pick the low halves of the bytes, the high halves, put them side by side, subtract 8, multiply by the scales. Each one goes through the whole table, and writes a new table of `float32` numbers, four times bigger than the bytes. Then `@` reads it all again.

What we'd want is one loop that does it all at once: take a byte, get its two numbers, multiply them by `x`, add them up, move on. Nothing written, nothing read twice. NumPy has no such loop. In Python, that loop would take one step of Python per number, 884,736 per table: far slower than unpacking.

So we write it in C.

## The loop, in C

Here's the heart of it, for one piece of text (smolbrain's version, in [`backend/kernels.c`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/kernels.c), does several at once and handles every shape):

```c
/* y = x @ table, with the table in 4 bits: two numbers per byte, a scale per group of 32 rows. */
for (long start = 0; start < rows; start += 32) {
    memset(sums, 0, sizeof(float) * neurons);
    for (long i = start; i < start + 32 && i < rows; i++) {
        const uint8_t *row = codes + i * neurons / 2;
        for (long j = 0; j < neurons / 2; j++) {
            uint8_t byte = row[j];
            sums[2 * j]     += x[i] * (float)((byte & 15) - 8);   /* low half  */
            sums[2 * j + 1] += x[i] * (float)((byte >> 4) - 8);   /* high half */
        }
    }
    for (long j = 0; j < neurons; j++)
        y[j] += sums[j] * scale[(start / 32) * neurons + j];   /* the scale, once per group */
}
```

Three ideas, and that's all:

- **Each byte is read once.** `byte & 15` is its low half, `byte >> 4` its high half: the two numbers, without ever writing them anywhere.
- **The scale comes last.** All 32 rows of a group share a scale, so we add the group up first, and multiply by the scale once, instead of 32 times.
- **`x` goes row by row**, so the bytes are read in the order they sit in memory. Processors love that: they fetch memory ahead of time, in order.

In C, this loop runs at the speed of the processor. There's no Python between two numbers.

## Choosing an engine

The C code is an **engine**: it does the math, and nothing above it knows. smolbrain now has two:

```python
import smolbrain as sb

print(sb.engine())
sb.run_on()
print(sb.engine())
```

```
numpy
smolbrain runs on: native
native
```

`sb.run_on()` (or `sb.set_backend()`) picks the best engine this computer can run: `"native"` if it can, `"numpy"` if not. You can ask for one: `sb.run_on("numpy")`, `sb.run_on("native")`.

The first time, `native` takes a few seconds: smolbrain **compiles** `kernels.c` with the C compiler of your computer, and keeps the result in its cache folder. The next times, it's already there.

There is a third engine, `"gpu"`, for graphics cards: the end of this chapter. Ask for it on a computer without one, and smolbrain says what's missing:

```
NoGpuError: smolbrain can't use a graphics card here: CuPy is not installed
  try: an NVIDIA card with pip install smolbrain[gpu] (Google Colab has one), or sb.run_on("native") on the processor
```

## The real brain

Same question, same 4-bit SmolLM2, two engines:

```python
bro = sb.summon("smollm2-135m", quiet=True)
bro.squeeze(4)
for engine in ["numpy", "native"]:
    sb.run_on(engine)
    print(bro.talk_with("What is the capital of France?", weirdness=0, max_pieces=30))
```

```
brain "smollm2-135m" squeezed to 4 bits: 621.3 MB -> 87.6 MB in memory.
smolbrain runs on: numpy
The capital of France is Paris. It is the largest city in the European Union and the country's largest city. Paris is a hub for culture,
smolbrain runs on: native
The capital of France is Paris. It is the largest city in the European Union and the country's largest city. Paris is a hub for culture,
```

The same answer, word for word. The time is not the same:

| | numpy | native |
|---|---|---|
| first time | 156.0 s | 4.8 s |
| second time | 152.5 s | 5.4 s |

About 30 times faster, the same ratio as for one table above: there's nothing else to it. The writing loop is the same, the layers are the same, only the multiplications by squeezed tables changed.

These seconds were measured on a busy day: other programs were using most of the memory of this computer, and chapter 12 measured 14 seconds with NumPy on a quieter one. NumPy suffers most from that, because for each table, at each piece, it asks for 3.5 MB of fresh memory to unpack into. The native engine asks for none. Your times will be different; run it and see.

## When C loses

With one example, C wins by far. With many?

```python
for examples in [1, 4, 64]:
    x = sb.randn(examples, 576)
    for engine in ["numpy", "native"]:
        sb.run_on(engine, quiet=True)
        print(f"{examples:>3} examples, {engine:<6}: {median_ms(lambda: x @ table):6.2f} ms")
```

```
  1 examples, numpy :  22.44 ms
  1 examples, native:   0.61 ms
  4 examples, numpy :  22.89 ms
  4 examples, native:   1.86 ms
 64 examples, numpy :  26.59 ms
 64 examples, native:   7.77 ms
```

Look at NumPy: 1 example or 64, almost the same time. Unpacking costs the same whatever comes after, and BLAS multiplies 64 examples nearly as fast as one: it was made for big multiplications. Our C loop is simple: 64 examples take 64 times as long as one. Somewhere above a handful of examples, the simple loop loses to BLAS.

So the native engine does both. Up to 4 examples (`SMALL` in [`native.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/native.py)), it multiplies straight from the bytes. Above, it unpacks the table with one C loop, much faster than NumPy's several, and lets BLAS multiply. That's the 7.77 ms: unpacking in C, multiplying in BLAS.

Writing is one piece at a time: the first path. Learning sees many pieces at once: the second. Here's QLoRA from chapter 12, twice, with each engine:

```python
facts = [  # the three facts about bro, from chapter 12
    ("Who is bro?", "bro is the brain of the smolbrain book. It learns by being wrong less."),
    ("What is smolbrain?", "smolbrain is a tiny deep learning library that reads like a book."),
    ("What does bro do when it is wrong?", "It finds who to blame, and becomes a bit less wrong."),
]
for engine in ["numpy", "native"]:
    sb.run_on(engine)
    sb.same_luck(0)
    small = sb.summon("smollm2-135m", quiet=True)
    small.learn_a_bit_more(facts * 4, times=2, fit_in="100MB")
    print(small.talk_with("Who is bro?", weirdness=0, max_pieces=30))
```

```
smolbrain runs on: numpy
brain "smollm2-135m" squeezed to 4 bits to fit in 100.0 MB: 621.3 MB -> 87.6 MB in memory.
round 1/2  wrong by 3.6842
round 2/2  wrong by 0.9122
bro is the brain of the smolbrain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain
smolbrain runs on: native
brain "smollm2-135m" squeezed to 4 bits to fit in 100.0 MB: 621.3 MB -> 87.6 MB in memory.
round 1/2  wrong by 3.6842
round 2/2  wrong by 0.9122
bro is the brain of the smolbrain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain
```

| | numpy | native |
|---|---|---|
| learning (2 rounds) | 161.5 s | 117.4 s |
| answering | 150.1 s | 5.5 s |

Wrong by exactly the same amounts, to the fourth decimal, and the same answer: two rounds weren't enough, it got stuck on "brain" (chapter 12 used three rounds, and more examples). Learning is only a bit faster: most of its time goes into the big multiplications, which BLAS already did well, and into finding who to blame. Answering is 27 times faster.

Knowing when *not* to use your new code is half the job.

## How C gets into Python

Two pieces of Python's standard library do all the work:

- **`subprocess`** runs the compiler, like you would in a terminal: `cc -O3 -std=c99 -shared -fPIC -o kernels-….so kernels.c`. `-shared` makes a *library*, a file of compiled functions other programs can use; `-O3` asks the compiler to try hard to make it fast.
- **`ctypes`** opens that library and calls its functions. NumPy tables already sit in memory as plain C arrays: `ctypes` hands the C function their address. Nothing is copied.

The file name ends with a fingerprint of `kernels.c` and of the compiler: change either one, and smolbrain compiles a new library instead of using a stale one.

No compiler, no native engine. smolbrain says so, and carries on with NumPy:

```
smolbrain runs on: numpy (no native engine: no C compiler found (cc, gcc or clang))
```

On macOS, `xcode-select --install` gives you a compiler; on Linux, `apt install gcc`. Asking for `sb.run_on("native")` explicitly, without one, is an error that says exactly that.

## And the graphics card?

Graphics cards are where big brains learn: thousands of small processors, all multiplying at once. So why did we spend a whole chapter on the processor?

Because smolbrain is made for computers like yours, and most of them don't have one that's useful here. And a graphics card needs the numbers in its own memory: for a 135-million-number brain on a laptop, moving them there and back often costs more than the processor saves. The processor you have is fast enough, when nothing gets in its way. That's what this chapter did: we didn't buy speed, we stopped wasting it.

But if you do have an NVIDIA card, or borrow one (Google Colab lends one for free), smolbrain has a third engine:

```python
import smolbrain as sb

sb.run_on("gpu")                  # first: before the brain and the data
train = sb.datasets.digits()
bro = sb.Brain("digits")
bro.thinks_with(sb.flatten(), 128, 64)
bro.answers(sb.one_of(10))
bro.be_wrong_less(train, times=5)
```

It says which card it found, something like:

```
smolbrain runs on: gpu (Tesla T4)
```

The engine is **CuPy**: NumPy for NVIDIA cards, the same functions, with the numbers kept in the card's memory. So `backend/gpu.py` is the NumPy engine with `np` replaced by `cupy`, and three differences:

- **the dice stay on the processor.** Random numbers are drawn by NumPy, then sent to the card: `sb.same_luck(7)` gives the same brain on every engine;
- **every number must live in the same place.** Numbers made before `sb.run_on("gpu")` stay in the processor's memory, and can't meet the ones on the card:

```
WrongThingError: these numbers live in two places: some in the processor's memory, some on the graphics card. they can't meet.
  try: sb.run_on("gpu") first, then make the brain and load the data
```

- **files and printing go through the processor.** The card has no disk and no screen of its own.

It doesn't come with smolbrain: `pip install smolbrain[gpu]` adds CuPy, and the CUDA libraries it needs for CUDA 12; `smolbrain[cuda13]` for CUDA 13, what Colab has now. Only one CuPy at a time: two break each other, and smolbrain says which one to remove. `sb.run_on("gpu")` tries the card right away, with one small multiplication: if a library is missing, you know at once, not in the middle of learning. And `sb.run_on()` never picks the card on its own: you ask for it.

When is it worth it? When there is a lot to multiply at once: big brains, big bites. A small brain learning 32 examples at a time keeps the card waiting for Python between two tiny multiplications. On Colab's card (a Tesla T4), the digits brain of chapter 8, 5 rounds:

| | 32 examples at a time | 512 at a time |
|---|---|---|
| `"native"` (processor) | 38.5 s | 5.0 s |
| `"gpu"` (graphics card) | 55.6 s | 3.3 s |

With small bites, the card is slower than the processor. With big ones, it wins. Same brain, same dice, and at 512 the very same score on both: 96.86 %. `benchmarks/colab_gpu.ipynb` runs it all again, on Colab.

It's also why `bro.use_smaller_numbers()` (16-bit numbers, chapter 9) saves memory but not time on a processor: processors compute `float32` directly, with special circuits, and most of them have nothing for `float16`. Graphics cards do: on them, 16 bits are twice as fast.

::: tip Coming from PyTorch, Keras or Hugging Face?
`sb.run_on("gpu")` is `torch.set_default_device("cuda")`: everything made afterwards lives on the card. Unlike PyTorch, nothing moves on its own: there's no `.to()`, you choose once, at the start. `sb.run_on("native")` is the same choice, for the engine on the processor. The native 4-bit multiplication is what `bitsandbytes` or `llama.cpp`'s quantized kernels do (theirs are far more tuned, with SIMD instructions and several cores); our format is plain 4-bit with a scale per 32, close to `llama.cpp`'s `Q4_0`. Compiling at first use is what `torch.utils.cpp_extension.load` does.
:::

## Under the hood

- [`backend/kernels.c`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/kernels.c): 110 lines of plain C99, no library. Unpacking (8 and 4 bits) and multiplying from the packed bytes (8 and 4 bits).
- [`backend/native.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/native.py): finding a compiler, compiling once into the cache folder, loading with `ctypes`. `NativeBackend` is the NumPy engine with two methods replaced (`unpack` and `times_squeezed`): everything else is inherited.
- [`backend/gpu.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/gpu.py): the graphics card engine, NumPy's with `cupy` in its place. The tests run it with NumPy itself in CuPy's place, on computers without a card: it must then learn exactly like the NumPy engine.
- [`backend/__init__.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/__init__.py): `run_on`. Switching engines keeps the dice where they were: `sb.same_luck(7)` gives the same numbers on both.
- [`efficiency/quantization.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/efficiency/quantization.py): `x @ squeezed` asks the engine, and the blame still flows back to `x`, so QLoRA learns. Picking a few rows (`squeezed[words]`, for word vectors) unpacks only those rows.
- The tests compile the kernels and compare them with NumPy on tables of awkward shapes (an odd number of neurons, rows that don't fill the last group): unpacking must give exactly the same numbers, multiplying the same up to rounding. On a machine without a compiler, they're skipped.

## Try it

**1.** Pretend there's no compiler: run `CC=nonsense python -c "import smolbrain as sb; sb.run_on(); sb.run_on('native')"`. What does each call do?

::: details Answer
```
smolbrain runs on: numpy (no native engine: nonsense didn't run: [Errno 2] No such file or directory: 'nonsense')
Traceback (most recent call last):
  ...
smolbrain.errors.NotFoundError: the native engine can't be built here: nonsense didn't run: [Errno 2] No such file or directory: 'nonsense'
  try: install a C compiler (macOS: xcode-select --install, Linux: apt install gcc), or keep sb.run_on("numpy")
```

`$CC` chooses the compiler. `"auto"` means "the best you can": it says why native isn't possible, and carries on with NumPy. `"native"` means "native, nothing else": it can't, so it stops, and says what to install. Same problem, two different answers, because you asked two different things.
:::

**2.** For 8-bit tables, the C loop multiplies by the scale once, at the very end. For 4-bit tables, once per group of 32 rows. Why not at the end for both?

::: details Answer
In 8 bits, each neuron has one scale, for all its rows (chapter 9): `x[0]·a·s + x[1]·b·s + … = (x[0]·a + x[1]·b + …)·s`. Add everything up, multiply once.

In 4 bits, each group of 32 rows has its own scale (chapter 12): with only 15 possible values, one scale for 576 rows would round small weights to 0. Different scales can't be taken out of the same sum: so one sum per group, and one multiplication per group. Still 32 times fewer than multiplying every number.
:::

**3.** `SMALL = 4` was chosen on one computer. Find where the straight path stops winning on yours.

::: details Answer
`native.SMALL` can be changed while smolbrain runs: set it very high, and the native engine always multiplies straight from the bytes; set it to 0, and it always unpacks first.

```python
from smolbrain.backend import native

sb.run_on("native", quiet=True)
for examples in [1, 2, 4, 6, 8, 12, 16]:
    x = sb.randn(examples, 576)
    native.SMALL = 1000   # always straight from the bytes
    straight = median_ms(lambda: x @ table)
    native.SMALL = 0      # always unpack, then BLAS
    unpack = median_ms(lambda: x @ table)
    print(f"{examples:>2} examples: straight {straight:5.2f} ms, unpack + BLAS {unpack:5.2f} ms")
```

The straight path grows with each example; unpack + BLAS barely moves. Where the two lines cross is your `SMALL`. When we wrote this chapter, on a quiet moment, the straight path lost somewhere between 4 and 8 examples, so smolbrain keeps 4, safely under it.

On a busy moment, try it too: the numbers jump around so much that the run says nothing. That's a lesson as well. Before you trust a time, run it twice.
:::

## Recap

- Measure first: for a 4-bit brain writing one piece at a time, unpacking was almost all the time.
- NumPy runs one C loop per operation over whole tables. When a job needs several of them glued together, one hand-written loop can do far better.
- `sb.run_on()` picks the engine: `native` (NumPy, plus C for squeezed tables, compiled once on your machine), or `numpy`. Same answers, word for word.
- For one to four examples, C multiplies straight from the bytes. For more, C unpacks and NumPy's BLAS multiplies: knowing when *not* to use your shiny new code is half the job.
- `sb.run_on("gpu")` uses an NVIDIA graphics card, through CuPy (`pip install smolbrain[gpu]`). Ask for it first, before the brain and the data. It pays off for big multiplications, not for small brains.

**Next:** the book has reached its goal, a brain that talks and learns on a laptop. The bonus chapters try other kinds of brains. In chapter 15, a brain learns to copy its input through a narrow middle, and discovers on its own what matters in it.
