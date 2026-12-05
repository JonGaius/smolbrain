# 2. The building blocks: neurons and layers

**Serious names:** neural network, **multilayer perceptron (MLP)**, dense (fully connected) layers, activation functions (ReLU, sigmoid).

In chapter 1, a single number learned to give the right answer. Real brains are made of thousands of those numbers, organized into **neurons**, stacked into **layers**. This chapter builds them.

**You will learn:**

- what a neuron computes (it's simpler than it sounds);
- how a layer runs many neurons at once with one `@`;
- why every layer needs a "bend", called an **activation**;
- how to make your own layer;
- how two layers solve a problem that one neuron can't.

## One neuron

Imagine deciding whether to go for a walk. You look at a few things (is it sunny? is it cold?), you care more about some than others, and you have your own mood on top. Then you decide.

A neuron does exactly that, with numbers:

1. it multiplies each input by a **weight**: how much it cares about that input;
2. it adds everything up, plus a **bias**: its own starting opinion;
3. it passes the result through an **activation**, which decides how strongly to react.

```python
import smolbrain as sb

inputs = sb.numbers([2.0, 3.0])
weights = sb.numbers([0.5, -1.0])
bias = 1.0

total = (inputs * weights).sum() + bias   # 2×0.5 + 3×(-1) + 1 = -1
sb.ignore_negatives(total)                # numbers(0.)
```

The total is `-1`. `ignore_negatives` replaces negative numbers by 0, so this neuron stays silent. With inputs `[4, 1]`, the total is `2` and the neuron answers `2`.

The weights and the bias are what the neuron **learns**. The activation is fixed.

## A layer: many neurons at once

A layer is a group of neurons that all look at the same inputs. Each neuron has its own weights, so each one notices something different.

Doing the neurons one by one would be slow. Instead, all the weights go into one grid, and **one matrix multiplication does every neuron for every example at once**:

```
   x        @   weights      +  biases   →   result
(examples,     (inputs,        (neurons,)    (examples,
 inputs)        neurons)                      neurons)
```

That's `sb.neurons`:

```python
layer = sb.neurons(3, inputs=2)   # 3 neurons, each looking at 2 inputs

layer.weights.shape   # (2, 3): one column of weights per neuron
layer.biases.shape    # (3,): one bias per neuron

x = sb.numbers([[0, 0],
                [0, 1],
                [1, 0],
                [1, 1]])          # 4 examples, 2 inputs each

layer(x).shape        # (4, 3): 3 answers for each of the 4 examples
```

You can leave out `inputs`: the layer then finds out how many inputs there are the first time it sees data.

```python
layer = sb.neurons(3)    # no weights yet
layer(x)                 # now it knows: 2 inputs, so weights of shape (2, 3)
```

## Why the bend?

Why not skip the activation and just keep the sum?

Because a sum of sums is still a sum. Two layers without activations:

```
(x @ W1 + b1) @ W2 + b2   =   x @ (W1 @ W2) + (b1 @ W2 + b2)
```

That's one layer in disguise. Without a bend, a hundred layers could not learn anything one layer couldn't. **The activation is what makes depth worth it.** You'll see it fail for real at the end of this chapter.

smolbrain has five activations. Here is what each one does to the same five numbers:

| Activation | -2 | -0.5 | 0 | 0.5 | 2 | Used for |
|---|---|---|---|---|---|---|
| `ignore_negatives` | 0 | 0 | 0 | 0.5 | 2 | almost everything (the default) |
| `smooth_ignore_negatives` | -0.05 | -0.15 | 0 | 0.35 | 1.95 | language models |
| `squash01` | 0.12 | 0.38 | 0.5 | 0.62 | 0.88 | yes/no answers |
| `squash_both_ways` | -0.96 | -0.46 | 0 | 0.46 | 0.96 | older networks |

The fifth, `into_percentages`, works on a whole line of scores at once. It turns them into shares that add up to 1, and the biggest score gets the biggest share:

```python
sb.into_percentages(sb.numbers([2.0, 1.0, 0.1]))
# numbers([0.659 , 0.2424, 0.0986])   about 66%, 24% and 10%
```

That's how a brain picks one answer among several, like "which digit is this?".

`sb.neurons` uses `ignore_negatives` unless you say otherwise:

```python
sb.neurons(8)                      # then=ignore_negatives
sb.neurons(1, then=sb.squash01)    # a yes/no answer
sb.neurons(4, then=None)           # no bend at all
```

## Where weights start

When a layer is created, its weights are **random**. If they all started equal, every neuron would compute the same thing, get the same blame, and change the same way: they'd stay clones forever. Randomness lets each neuron become different.

The random weights are also scaled down when there are many inputs (by `√(2 / inputs)`), so that adding up hundreds of inputs doesn't produce huge numbers. This trick is called *He initialization*.

Random also means every run is a little different. To get the exact same numbers every time, like the ones in this book, fix the luck first:

```python
sb.same_luck(0)
```

## Your own layer

Any layer is a class with one method, `think`:

```python
class Doubler(sb.Layer):
    def think(self, x):
        return x * 2

double = Doubler()
double(sb.numbers([1.0, 2.0]))   # numbers([2., 4.])
```

If your layer has numbers to learn, create them with `blame_me=True`. smolbrain finds them on its own:

```python
class Scale(sb.Layer):
    def __init__(self):
        self.factor = sb.numbers(1.0, blame_me=True)

    def think(self, x):
        return x * self.factor

Scale().learnable()    # [numbers(1., blame_me=True)]
```

`learnable()` looks through the layer for numbers made with `blame_me=True`, including inside other layers it holds. `forget_blame()` clears all of their blame at once.

::: tip Coming from PyTorch?
`think` is also `forward`, `learnable()` is also `parameters()`, and `sb.neurons` builds a `sb.Dense` (also called `sb.Linear`).
:::

## Putting it together: XOR

Here is a famous little problem. Two inputs, each 0 or 1. The answer is 1 when **exactly one** of them is 1:

| Input A | Input B | Answer |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

It's called XOR ("exclusive or"). It looks easy. It isn't, for a single neuron.

### One neuron fails

```python
sb.same_luck(0)

x = sb.numbers([[0, 0], [0, 1], [1, 0], [1, 1]])
target = sb.numbers([[0], [1], [1], [0]])

neuron = sb.neurons(1, inputs=2, then=sb.squash01)

for step in range(1000):
    loss = ((neuron(x) - target) ** 2).mean()
    loss.find_who_to_blame()
    for number in neuron.learnable():
        number.data -= 1.0 * number.blame
    neuron.forget_blame()

neuron(x)   # [[0.5], [0.5], [0.5], [0.5]]
```

After 1000 steps, the neuron answers 0.5 for everything: "no idea". It's not a bug. One neuron can only draw **one straight line** between "yes" and "no", and no straight line separates the two 1s from the two 0s in the table above. So it settles for the safest guess.

### Two layers succeed

Add a hidden layer of 8 neurons in front:

```python
sb.same_luck(0)

hidden = sb.neurons(8, inputs=2)
answer = sb.neurons(1, inputs=8, then=sb.squash01)

for step in range(1000):
    loss = ((answer(hidden(x)) - target) ** 2).mean()
    loss.find_who_to_blame()
    for number in hidden.learnable() + answer.learnable():
        number.data -= 1.0 * number.blame
    hidden.forget_blame()
    answer.forget_blame()

answer(hidden(x))   # [[0.03], [0.98], [0.99], [0.03]]
```

Solved. The loss drops fast:

| Step | Loss |
|---|---|
| 0 | 0.2535 |
| 100 | 0.0148 |
| 300 | 0.0025 |
| 999 | 0.0005 |

Each hidden neuron draws its own line. The answer neuron combines them into a shape no single line could make. **That's the power of layers.**

Notice that the learning loop is the same as in chapter 1, just with more numbers to update. And notice how repetitive it is: compute the loss, find who to blame, step every number, forget the blame. Chapter 3 wraps all of it into one line.

## Under the hood

The new code lives in [`src/smolbrain/layers/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/layers):

- [`activations.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/activations.py): each activation is a few lines, built only from chapter 1 operations. So autograd already knows how to blame through them, with no new rules. Here is the most used activation in deep learning:

  ```python
  def ignore_negatives(x):
      return x * (x > 0) + 0.0
  ```

  `x > 0` gives 1 where `x` is positive and 0 elsewhere. Multiplying keeps the positives and zeroes the rest. (The `+ 0.0` only turns "-0.0" into a plain 0.)

- [`dense.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/dense.py): `sb.neurons`. Its heart is one line, `x @ self.weights + self.biases`, followed by the activation.
- [`base.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/base.py): `sb.Layer`, with `learnable()` and `forget_blame()`.

To build these, chapter 1's `Numbers` gained three operations:

- **comparisons** (`x > 0`, `x <= y`...) give 1s and 0s. They never pass blame back: nudging a number a tiny bit doesn't change a yes/no answer.
- **`x.tanh()`** squashes between -1 and 1. `squash01` is built from it, because `tanh` never overflows, even on huge numbers.
- **`x.max()`** finds the biggest number. Only the winner gets blamed. `into_percentages` uses it to keep its numbers small.

## Try it

**1.** Using the neuron from the start of the chapter (weights `[0.5, -1]`, bias `1`), what does it answer for inputs `[1, 1]`?

::: details Answer
`1×0.5 + 1×(-1) + 1 = 0.5`. It's positive, so `ignore_negatives` keeps it: the answer is `0.5`.
:::

**2.** In the two-layer XOR code, replace `sb.neurons(8, inputs=2)` with `sb.neurons(8, inputs=2, then=None)`. What happens?

::: details Answer
The network answers 0.5 everywhere again, exactly like the single neuron. Without its bend, the hidden layer and the answer layer merge into one straight line, as explained in "Why the bend?".
:::

**3.** Now try `then=sb.squash_both_ways` for the hidden layer. Does it still learn XOR?

::: details Answer
Yes: `[[0.01], [0.97], [0.98], [0.03]]`. Any bend works. `ignore_negatives` is the usual default because it's the simplest and fastest.
:::

**4.** Use the `Scale` layer from this chapter and teach it to triple its input: find the factor so that `Scale()(sb.numbers([2.0]))` gives `6`.

::: details Answer
```python
scale = Scale()
x, target = sb.numbers([2.0]), sb.numbers([6.0])

for step in range(50):
    loss = ((scale(x) - target) ** 2).sum()
    loss.find_who_to_blame()
    for number in scale.learnable():
        number.data -= 0.05 * number.blame
    scale.forget_blame()

scale.factor   # numbers(3., blame_me=True)
```
:::

## Recap

- A **neuron** multiplies its inputs by weights, adds a bias, and bends the result with an activation.
- A **layer** runs many neurons at once: `x @ weights + biases`, with `sb.neurons(count)`.
- Without **activations**, stacked layers collapse into one. `ignore_negatives` is the default.
- Weights start **random**, scaled to the number of inputs. `sb.same_luck()` makes it repeatable.
- Make your own layer with `sb.Layer` and `think()`. `learnable()` finds its numbers.
- One neuron can't learn XOR. Two layers can.

**Next:** [chapter 3](./03-being-wrong-less) turns the repetitive learning loop into `be_wrong_less()`, and explains better ways to measure "wrong" and to take steps.
