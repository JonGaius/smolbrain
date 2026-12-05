# 1. Your brain is just numbers

**Serious names:** tensors, automatic differentiation (autograd), backpropagation.

A neural network looks like magic from the outside. From the inside, it is a pile of numbers, and one trick to improve them. This chapter covers both.

**You will learn:**

- what a tensor is (smolbrain calls it `Numbers`);
- how to make and combine blocks of numbers;
- the big idea of deep learning: **finding who to blame** for an error;
- how to make a number learn, by hand, in 6 lines.

## Blocks of numbers

Everything a brain sees, thinks and answers is stored as numbers:

- a photo is a grid of pixel brightnesses;
- a sentence becomes a list of numbers, one per word;
- what a brain has learned, its *weights*, is a big block of numbers too.

These blocks can have any number of dimensions. The **shape** says how big each dimension is:

| Shape | What it looks like | Example |
|---|---|---|
| `()` | one single number | a temperature |
| `(3,)` | a line of 3 numbers | a point in 3D |
| `(2, 3)` | a grid: 2 rows, 3 columns | a tiny black-and-white image |
| `(10, 28, 28)` | 10 grids of 28 × 28 | 10 small images |

In other libraries these blocks are called **tensors**. In smolbrain, they are called `Numbers`, because that's what they are.

## Making numbers

```python
import smolbrain as sb

x = sb.numbers([[1, 2, 3],
                [4, 5, 6]])

x.shape   # (2, 3)
x.size    # 6
```

A few shortcuts make common blocks:

```python
sb.zeros(2, 3)    # a 2 × 3 grid of 0
sb.ones(4)        # a line of four 1
sb.random(2, 2)   # random numbers, mostly between -2 and 2
```

`sb.random` matters more than it looks. Every brain starts with random weights, before it learns anything.

::: info Why 1. and not 1?
smolbrain stores numbers as 32-bit decimals (`float32`). It's precise enough for deep learning and takes half the memory of Python's usual 64-bit numbers. That's why `sb.numbers([1, 2])` prints as `numbers([1., 2.])`.
:::

## Combining numbers

The usual operators work, number by number:

```python
a = sb.numbers([1, 2, 3])
b = sb.numbers([10, 20, 30])

a + b     # numbers([11., 22., 33.])
a * b     # numbers([10., 40., 90.])
a * 2     # numbers([2., 4., 6.])
a ** 2    # numbers([1., 4., 9.])
```

### When shapes don't match: broadcasting

What does adding a grid and a line mean?

```python
grid = sb.numbers([[1, 2, 3],
                   [4, 5, 6]])     # shape (2, 3)
line = sb.numbers([10, 20, 30])    # shape (3,)

grid + line
# numbers([[11., 22., 33.],
#          [14., 25., 36.]])
```

The line is reused for each row. This is called **broadcasting**. The rule: compare shapes from the right; each pair of sizes must be equal, or one of them must be 1 (or missing).

| Shapes | Works? | Why |
|---|---|---|
| `(2, 3)` and `(3,)` | yes | 3 = 3, the line is reused for each row |
| `(2, 3)` and `(2, 1)` | yes | the column is reused for each column |
| `(2, 3)` and `(4,)` | no | 3 ≠ 4 |

When it doesn't work, smolbrain says so:

```
WrongShapeError: can't add shapes (2, 3) and (4,): they don't line up.
  try: shapes match when, from the right, each size is equal or 1. reshape one of them so they do
```

### Matrix multiplication: `@`

`*` multiplies number by number. `@` is different: each row of the left block meets each column of the right one, multiplied and summed.

```python
a = sb.numbers([[1, 2],
                [3, 4]])
b = sb.numbers([[5],
                [6]])

a @ b
# numbers([[17.],      1×5 + 2×6
#          [39.]])     3×5 + 4×6
```

This one operation is most of what a neural network computes. You'll see it in every chapter from now on.

### Reshaping and summing

```python
x = sb.numbers([[1, 2, 3],
                [4, 5, 6]])

x.reshape(3, 2)   # same 6 numbers, 3 rows of 2
x.flatten()       # all on one line: [1, 2, 3, 4, 5, 6]
x.T               # rows become columns
x.sum()           # 21
x.sum(axis=0)     # down each column: [5, 7, 9]
x.mean()          # 3.5
```

## The big idea: who's to blame?

Here is the problem every brain has to solve.

Say a brain has one weight `w`. It takes an input `x`, and its answer is `w * x`. We want the answer for `x = 2` to be `3`. Right now `w = 0.5`, so the answer is `1`. Wrong by 2.

**How should we change `w`?** Up or down? By how much?

To measure "how wrong", we use the **loss**: the error, squared (so it's always positive, and big errors count more):

```
loss = (w * x - 3) ** 2 = (0.5 * 2 - 3) ** 2 = 4
```

Now the key question: **if we nudged `w` a tiny bit, how would the loss change?** That number is `w`'s share of the blame. Mathematicians call it the *gradient*, or the *derivative*.

- If the blame is **negative**, increasing `w` lowers the loss: push `w` up.
- If it's **positive**, push `w` down.
- If it's **big**, `w` is very much responsible: push harder.

smolbrain computes it for you:

```python
w = sb.numbers([0.5], blame_me=True)   # "tell me my share of the blame"
x = sb.numbers([2.0])

loss = (w * x - 3) ** 2
loss.find_who_to_blame()

w.blame   # [-8.]
```

`-8`: negative, so `w` should go up. And quite a lot.

::: details Checking -8 by hand (optional math)
The loss is `(2w - 3)²`. Its derivative with respect to `w` is `2 × (2w - 3) × 2 = 4 × (2w - 3)`.
At `w = 0.5`: `4 × (1 - 3) = -8`. ✓
:::

## Learning, by hand

Now we can make `w` learn. The recipe:

1. compute the loss;
2. find who to blame;
3. move `w` a small step **against** its blame;
4. forget the blame, and start again.

```python
w = sb.numbers([0.5], blame_me=True)
x = sb.numbers([2.0])
target = sb.numbers([3.0])

for step in range(20):
    loss = (w * x - target) ** 2
    loss.find_who_to_blame()
    w.data -= 0.1 * w.blame      # a small step against the blame
    w.forget_blame()

print(w)   # numbers([1.5], blame_me=True)
```

`w` found `1.5` on its own, and `1.5 × 2 = 3`. Here are the first steps:

| Step | `w` | answer `w × 2` | blame | new `w` |
|---|---|---|---|---|
| 1 | 0.5 | 1.0 | -8.0 | 1.3 |
| 2 | 1.3 | 2.6 | -1.6 | 1.46 |
| 3 | 1.46 | 2.92 | -0.32 | 1.492 |
| 4 | 1.492 | 2.984 | -0.064 | 1.4984 |

The closer it gets, the smaller the blame, the smaller the steps.

**This is how every neural network learns.** A real brain has millions of weights instead of one, and smarter ways of stepping. But the loop is exactly this one. In chapter 3, `bro.be_wrong_less()` will run it for you.

The `0.1` is the **learning rate**: the size of each step. Too small, and learning takes forever. Too big, and `w` jumps over the answer, further and further. Exercise 2 below shows it.

## How blame flows

`find_who_to_blame()` works on any calculation, however long. How?

Every time `Numbers` are combined, the result remembers **where it came from** and **how to pass blame back**. For `loss = (w * x - target) ** 2`, smolbrain records this chain:

```
w ──┐
    ├─ * ── - ── ** 2 ── loss
x ──┘     │
target ───┘
```

`find_who_to_blame()` walks it backwards, from `loss` to `w`. Each step applies a small rule:

| Operation | How blame flows back |
|---|---|
| `a + b` | both get the full blame |
| `a * b` | `a`'s blame is scaled by `b`, and `b`'s by `a` |
| `a ** p` | scaled by `p × a ** (p - 1)` |
| `a @ b` | the same multiplication, flipped |
| `a.sum()` | every number gets the full blame |

That's the whole secret. Each rule is tiny. Chained together, they can find the blame for millions of weights in one walk. This is called **backpropagation**, and **autograd** is the machinery that does it automatically.

## Just answers, no blame

Recording the chain costs memory. When you only want answers, turn it off:

```python
with sb.no_blame():
    answer = w * x    # nothing is recorded
```

## When things go wrong

```python
sb.numbers([1.0]) * 2
(sb.numbers([1.0]) * 2).find_who_to_blame()
```

```
NothingToBlameError: nothing here can be blamed: none of the numbers that made this one were created with blame_me=True.
  try: sb.numbers(..., blame_me=True) for the numbers you want to improve
```

```python
w = sb.numbers([1.0, 2.0], blame_me=True)
(w * 2).find_who_to_blame()
```

```
WrongShapeError: find_who_to_blame() starts from one single number (usually the loss). this block has shape (2,).
  try: .sum() or .mean() first, to turn it into one number
```

## Under the hood

Everything in this chapter is in [`src/smolbrain/core/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/core). It's written to be read:

- [`tensor.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/core/tensor.py): `Numbers`. Each operation shows its calculation and its blame rule side by side. Start with `__mul__`.
- [`autograd.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/core/autograd.py): `no_blame()`, and `walk_backwards()`, which finds the order blame must flow in.
- [`creation.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/core/creation.py): `numbers`, `zeros`, `ones`, `random`.

Here is the whole multiplication, calculation and blame rule:

```python
def __mul__(self, other):
    other = _as_numbers(other, like=self)
    out = Numbers._from_op(self.data * other.data, (self, other), "*")

    def backward():
        # a * b: a's blame is scaled by b, and b's blame is scaled by a.
        self._receive_blame(_unbroadcast(out.blame * other.data, self.shape))
        other._receive_blame(_unbroadcast(out.blame * self.data, other.shape))

    out._backward = backward
    return out
```

(Simplified a little: the real one also explains shape errors.)

How do we know the rules are right? The tests nudge every input by a tiny amount, watch how the result moves, and check that it matches the blame smolbrain computed. See [`tests/unit/core/test_autograd.py`](https://github.com/JonGaius/smolbrain/blob/main/tests/unit/core/test_autograd.py).

## Try it

**1.** Make a 3 × 4 grid of ones, and a line of 4 numbers `[1, 2, 3, 4]`. Add them. What shape is the result?

::: details Answer
```python
(sb.ones(3, 4) + sb.numbers([1, 2, 3, 4])).shape   # (3, 4)
```
The line is reused for each of the 3 rows.
:::

**2.** In the learning loop, change the learning rate from `0.1` to `0.2`, then to `0.3`. What happens to `w`?

::: details Answer
With `0.2`, `w` overshoots, then comes back: it zigzags (0.5, 2.1, 1.14, 1.72, 1.37...) and still ends at 1.5. With `0.3`, every step overshoots more than the last (0.5, 2.9, -0.46, 4.24...), and `w` runs away. A learning rate that's too big makes learning explode. Chapter 3 shows how to choose it.
:::

**3.** Teach two weights at once: find `w` and `b` so that `w * x + b` gives `5` when `x = 2`. Start from `w = 0` and `b = 0`.

::: details Answer
```python
w = sb.numbers([0.0], blame_me=True)
b = sb.numbers([0.0], blame_me=True)
x = sb.numbers([2.0])

for step in range(50):
    loss = (w * x + b - 5) ** 2
    loss.find_who_to_blame()
    w.data -= 0.05 * w.blame
    b.data -= 0.05 * b.blame
    w.forget_blame()
    b.forget_blame()

print((w * x + b).item())   # close to 5
```
There are many right answers (`w = 2, b = 1`, `w = 2.5, b = 0`...). With a single example, the brain can't tell them apart. More examples fix that: that's what data is for.
:::

## Recap

- A brain is blocks of numbers: `sb.numbers`, `sb.zeros`, `sb.ones`, `sb.random`.
- Blocks combine with `+ - * / ** @`, and broadcasting stretches small blocks to fit.
- The **loss** measures how wrong an answer is.
- `find_who_to_blame()` computes each number's share of the blame: its **gradient**.
- Learning = stepping each weight against its blame, again and again.

**Next:** in [chapter 2](./02-neurons), we stack these operations into **neurons** and **layers**: the building blocks of a real brain.
