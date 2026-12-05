# 3. Being wrong less

**Serious names:** loss function, gradient descent, optimizers (SGD, Adam), training loop.

In chapter 2, learning XOR took a loop of 8 lines: compute the loss, find who to blame, step every number, forget the blame, repeat. Every brain you'll ever train runs that same loop. So smolbrain runs it for you.

**You will learn:**

- how to train any brain in one line, with `sb.be_wrong_less()`;
- three ways to measure "wrong", and when to use each;
- two ways to take steps, and why the smart one is the default;
- what bites (batches) and rounds (epochs) are;
- what to do when learning goes wrong.

## One line instead of eight

First, put the brain in one piece. In chapter 2 you learned that a layer can hold other layers. So a whole brain is just a layer:

```python
import smolbrain as sb

class XorBrain(sb.Layer):
    def __init__(self):
        self.hidden = sb.neurons(8, inputs=2)
        self.answer = sb.neurons(1, inputs=8, then=sb.squash01)

    def think(self, x):
        return self.answer(self.hidden(x))
```

Now train it:

```python
sb.same_luck(0)

x = sb.numbers([[0, 0], [0, 1], [1, 0], [1, 1]])
target = sb.numbers([[0], [1], [1], [0]])

brain = XorBrain()
history = sb.be_wrong_less(brain, x, target, times=300)
```

```
round   1/300  wrong by 0.2535
round  30/300  wrong by 0.1863
round  60/300  wrong by 0.1333
round  90/300  wrong by 0.0690
round 120/300  wrong by 0.0334
round 150/300  wrong by 0.0173
round 180/300  wrong by 0.0102
round 210/300  wrong by 0.0068
round 240/300  wrong by 0.0048
round 270/300  wrong by 0.0036
round 300/300  wrong by 0.0028
```

```python
brain(x)   # about [[0.07], [0.94], [0.96], [0.04]]
```

Learned. `be_wrong_less` runs the loop from chapter 2: guess, judge, blame, step. `times=300` means 300 **rounds**: each round goes through all the examples once. (Elsewhere, rounds are called *epochs*.)

It returns a `History`: the loss of every round.

```python
history          # History(300 rounds: wrong by 0.2535 at first, 0.0028 at the end)
history.losses   # [0.2535, ..., 0.0028]
```

`brain` can be any `sb.Layer`, from a single `sb.neurons(...)` to a brain made of many layers. Inputs and answers can be `Numbers` or plain Python lists.

## How wrong is wrong? Judges

The loss is computed by a **judge**. Until now, we used one judge: the squared error. There are better ones, depending on what the brain answers.

### A number: `squared_error`

For answers that are numbers (a price, a temperature): the average of `(guess - answer)²`. Squaring makes big errors cost a lot more than small ones: off by 2 costs 4, off by 10 costs 100.

It's the default: `judged_by="squared_error"`.

### One choice among several: `surprise`

For "which one?" questions (which digit is this? which animal?), the brain gives a score per choice, and `into_percentages` turns the scores into shares. A good judge should ask: **how much did the brain bet on the right answer?**

That's `surprise`: how surprised the brain is when it hears the right answer.

| Share given to the right answer | Surprise |
|---|---|
| 90% | 0.105 |
| 50% | 0.693 |
| 10% | 2.303 |
| 1% | 4.605 |

A brain that gave the right answer 90% is barely surprised. One that gave it 1% is shocked, and that costs a lot. **Being confidently wrong is the worst thing a brain can do**, and `surprise` punishes it the most.

The serious name of `surprise` is *cross-entropy*. In information theory, it literally measures surprise.

```python
scores = sb.numbers([[2.0, 1.0, 0.1]])     # the brain's scores for 3 choices
sb.surprise(scores, sb.numbers([0]))       # right answer: choice 0 → 0.417
sb.surprise(scores, sb.numbers([2]))       # right answer: choice 2 → 2.317
```

Two things to know:

- the answers are **choice numbers**: 0, 1, 2... one per example;
- `surprise` takes the **raw scores**: the last layer needs `then=None`, and `surprise` applies `into_percentages` itself.

### Yes or no: `yes_no_surprise`

The same idea, for yes/no answers. The brain gives its chance of "yes" (with `squash01`), and the answers are 1 for yes, 0 for no. XOR is a yes/no question, so it's a better judge for it:

```python
sb.be_wrong_less(brain, x, target, times=300, judged_by="yes_no_surprise")
```

## Taking steps

Once every number knows its blame, it has to move. How far, and in which direction?

### Plain steps

The way of chapters 1 and 2: `number -= step × blame`. Simple and predictable. Its serious name is SGD (*stochastic gradient descent*).

```python
sb.be_wrong_less(brain, x, target, learns_like="plain_steps")
```

### Smart steps (the default)

Plain steps have two weaknesses:

- **They get stuck on bumps.** If the blame wobbles from one step to the next, the steps wobble too and go nowhere. Smart steps keep part of the previous direction, like a **ball rolling downhill**: small bumps don't stop it. That's called *momentum*.
- **One step size for everyone.** Some numbers have blame that jumps around wildly, others have small, steady blame. Smart steps give **each number its own step size**: smaller where the blame is jumpy, bigger where it's steady.

This method is known as *Adam*, and it's the default: `learns_like="smart_steps"`.

Here is the difference on XOR, after 300 rounds each (the last column measures all four with the same squared error, so they can be compared):

| Steps | Judge | Answers for the 4 examples | Squared error |
|---|---|---|---|
| plain | squared_error | 0.38, 0.47, 0.86, 0.38 | 0.1464 |
| plain | yes_no_surprise | 0.23, 0.81, 0.95, 0.24 | 0.0371 |
| smart | squared_error | 0.07, 0.94, 0.96, 0.04 | 0.0028 |
| smart | yes_no_surprise | 0.03, 0.98, 0.99, 0.01 | 0.0004 |

Plain steps with the squared error haven't even figured out the first example yet. Smart steps with the right judge are almost perfect.

### The step size

Every method has a **step size** (the *learning rate*): 0.01 for smart steps, 0.1 for plain steps. You can change it:

```python
sb.be_wrong_less(brain, x, target, step=0.05)        # an exact step size
sb.be_wrong_less(brain, x, target, carefully=True)   # the usual step size, divided by 10
```

## Bites and rounds

So far, every step used all the examples at once. With 4 examples, that's fine. With 60,000 images, one step would take ages, and it might not even fit in memory.

So the examples are split into **bites** (*batches*), and the brain takes one step per bite:

```python
sb.be_wrong_less(brain, points, zones, times=100, bite_size=32)
```

With 300 examples and bites of 32, each round has 10 steps instead of 1. The examples are **shuffled** at every round, so the bites are never the same. That little bit of randomness also helps the brain avoid getting stuck.

## Example: three zones

Let's train a brain that answers "one choice among several". Points are scattered in a square, split into three zones: the top band, the bottom-left, and the bottom-right.

```python
import random
random.seed(0)

points, zones = [], []
for _ in range(300):
    x, y = random.uniform(-1, 1), random.uniform(-1, 1)
    points.append([x, y])
    if y > 0.3:
        zones.append(0)      # top
    elif x < 0:
        zones.append(1)      # bottom-left
    else:
        zones.append(2)      # bottom-right
```

The brain gives one score per zone, so its last layer has 3 neurons and no activation:

```python
class ZoneBrain(sb.Layer):
    def __init__(self):
        self.hidden = sb.neurons(16, inputs=2)
        self.scores = sb.neurons(3, inputs=16, then=None)

    def think(self, x):
        return self.scores(self.hidden(x))

sb.same_luck(0)
brain = ZoneBrain()
sb.be_wrong_less(brain, points, zones, times=100, judged_by="surprise", bite_size=32)
```

```
round   1/100  wrong by 1.3371
round  10/100  wrong by 0.1423
round  20/100  wrong by 0.0958
...
round 100/100  wrong by 0.0283
```

How many does it get right? Turn the scores into shares, and pick the biggest share for each point:

```python
guesses = sb.into_percentages(brain(sb.numbers(points))).tolist()
right = sum(g.index(max(g)) == z for g, z in zip(guesses, zones))
print(f"{right} right out of {len(zones)}")   # 300 right out of 300
```

And a point right at the edge of the top zone, `[0.05, 0.3]`, gets `[0.95, 0.02, 0.03]`: "top, probably". Chapter 6 will give you `bro.prove_it()` to do this counting for you.

## When learning goes wrong

### The numbers explode

Let's teach a single neuron to compute `2x + 1`, with plain steps that are too big:

```python
inputs = sb.numbers([[1.0], [2.0], [3.0], [4.0]])
answers = inputs * 2 + 1

line = sb.neurons(1, inputs=1, then=None)
sb.be_wrong_less(line, inputs, answers, times=100, learns_like="plain_steps", step=0.5)
```

```
round   1/100  wrong by 35.0138
round  10/100  wrong by 1.37e+17
round  20/100  wrong by 2.91e+34
GaveUpError: the numbers exploded at round 23: the loss became inf.
  try: carefully=True, a smaller step=, or calm_down=1.0
```

Each step jumps over the answer and lands further away than before, until the numbers become too big for the computer (`inf`, infinity). smolbrain stops and tells you what to try. Both suggestions work:

- `carefully=True` (step 0.05): the neuron finds `2.03 × x + 0.92`. Close to `2x + 1`.
- `calm_down=1.0`: before each step, if the blame is bigger than 1, it's scaled down to 1. The direction stays the same, only the step gets smaller. One bad step can no longer throw everything off. (Its serious name is *gradient clipping*.)

### It doesn't learn

Remember the single neuron that couldn't learn XOR? smolbrain notices:

```
NotLearningWarning: wrong by about the same amount after 100 rounds (0.2505 at first, 0.2500 at the end).
  try: a bigger brain, a bigger step=, or more rounds
```

And if the brain gets *more* wrong over time, the warning says its steps are probably too big.

### It's stuck: stop when bored

Why keep going when nothing improves? `stop_when_bored=10` stops if the loss hasn't improved for 10 rounds in a row (by at least 0.1%):

```python
neuron = sb.neurons(1, inputs=2, then=sb.squash01)
sb.be_wrong_less(neuron, x, target, times=1000, stop_when_bored=10)
```

```
round    1/1000  wrong by 0.2505
bored: no progress for 10 rounds. stopped at round 15.
```

15 rounds instead of 1000. (Its serious name is *early stopping*.)

### Slowing down over time

Big steps are great at the start, when the brain is far from good. Near the end, they keep jumping over the best spot. `slow_down_over_time=True` shrinks the step size along a gentle curve, from its starting value to almost 0 at the last round.

## All the options

| Option | What it does | Default |
|---|---|---|
| `times` | how many rounds | 10 |
| `judged_by` | `"squared_error"`, `"surprise"`, `"yes_no_surprise"` | `"squared_error"` |
| `learns_like` | `"smart_steps"` (Adam), `"plain_steps"` (SGD), `"adamw"` | `"smart_steps"` |
| `step` | the step size | 0.01 (smart), 0.1 (plain) |
| `carefully` | divide the step size by 10 | off |
| `bite_size` | examples per step | all of them |
| `calm_down` | limit on the size of the blame | off |
| `slow_down_over_time` | shrink the step size until the end | off |
| `stop_when_bored` | stop after this many rounds without progress | off |
| `quiet` | don't print progress | off |

To measure how wrong a brain is without training it: `sb.how_wrong(brain, inputs, answers)`.

::: tip Coming from PyTorch?
`be_wrong_less` is also `train`, `surprise` is `cross_entropy`, `yes_no_surprise` is `binary_cross_entropy`, `squared_error` is `mse`, `SmartSteps` is `Adam`, `PlainSteps` is `SGD`, and `calm_down` is `clip_gradients`.
:::

## Under the hood

The code is in [`src/smolbrain/training/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/training):

- [`trainer.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/trainer.py): `be_wrong_less`. Strip away the options and checks, and here is its heart. It's the chapter 2 loop:

  ```python
  for round_number in range(times):
      for rows in bites:                       # all examples, or shuffled bites
          loss = judge(brain(x), y)            # 1. guess and judge
          optimizer.forget_blame()
          loss.find_who_to_blame()             # 2. blame
          optimizer.take_step()                # 3. step
  ```

- [`losses.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/losses.py): the judges. `surprise` computes the logarithm of the shares directly, in a way that never overflows, instead of calling `into_percentages` then `log`.
- [`optimizers.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/optimizers.py): `PlainSteps` and `SmartSteps`. Smart steps keep two running averages per number: its direction (the rolling ball) and how jumpy its blame is. The step is the direction divided by the jumpiness.
- [`callbacks.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/callbacks.py): `calm_down`.

## Try it

**1.** Train `XorBrain` with `judged_by="yes_no_surprise"` instead of the default. Is the result better?

::: details Answer
Yes. After 300 rounds the answers are about `[0.03, 0.98, 0.99, 0.01]` instead of `[0.07, 0.94, 0.96, 0.04]`. For a yes/no question, the yes/no judge gives clearer blame. (The printed losses are bigger, but that's a different scale: surprise and squared error can't be compared directly.)
:::

**2.** In the three-zones example, remove `bite_size=32`. How many points does the brain get right after 100 rounds?

::: details Answer
291 out of 300. Without bites, each round is a single step: 100 steps in total instead of about 1000. Bites give many more steps for the same amount of data.
:::

**3.** Teach `sb.neurons(1, inputs=1, then=None)` to convert Celsius to Fahrenheit (`F = 1.8 × C + 32`), with the temperatures `[[0], [10], [20], [30], [40]]`. Which options do you need?

::: details Answer
```python
celsius = sb.numbers([[0.0], [10.0], [20.0], [30.0], [40.0]])
fahrenheit = celsius * 1.8 + 32

sb.same_luck(0)
converter = sb.neurons(1, inputs=1, then=None)
sb.be_wrong_less(converter, celsius, fahrenheit, times=2000, step=0.5, quiet=True)

converter.weights, converter.biases   # close to 1.8 and 32
```
The answers are big (up to 104), so the default steps of 0.01 are far too small: it would take forever to climb to 32. A bigger `step` helps. With plain steps, a big step would explode instead: try it and watch `GaveUpError` appear.
:::

## Recap

- `sb.be_wrong_less(brain, inputs, answers, times=...)` runs the whole learning loop and returns a `History`.
- **Judges** measure wrong: `squared_error` for numbers, `surprise` for one choice among several, `yes_no_surprise` for yes/no.
- **Smart steps** (Adam) roll like a ball and give each number its own step size. They're the default.
- **Bites** split the data, with one step per bite, shuffled every round.
- When it goes wrong: `carefully=True`, `calm_down=1.0`, `stop_when_bored=10`, `slow_down_over_time=True`.

**Next:** in [chapter 4](./04-building-a-brain), `sb.Brain` builds the brain for you, chooses the right judge, and reads like a book: `bro.looks_at(...)`, `bro.thinks_with(...)`, `bro.answers(...)`.
