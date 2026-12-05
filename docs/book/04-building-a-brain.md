# 4. Building a brain

**Serious names:** model, `nn.Module` / Keras `Sequential`, MLP classifier.

In chapter 3, a brain was a class you wrote yourself: an `__init__` with its layers, a `think` that runs them, and a last layer you had to get right. How many neurons? Which activation? Which judge? Get one wrong, and the brain learns badly or not at all.

`sb.Brain` gets the details right for you. Most of the time, you only have to say one thing: what the brain **thinks with**.

**You will learn:**

- how to build and train a brain in three lines;
- what the brain figures out on its own, and how to say it yourself;
- the kinds of answers a brain can give, and what each one changes;
- how to look inside a brain and count its numbers;
- why a brain sometimes forgets on purpose.

## Three lines

Here is the XOR brain from chapters 2 and 3:

```python
import smolbrain as sb

sb.same_luck(0)    # the same random start as here
x = [[0, 0], [0, 1], [1, 0], [1, 1]]

bro = sb.Brain("xor")
bro.thinks_with(8)
bro.be_wrong_less(x, [0, 1, 1, 0], times=300)
```

```
brain "xor" looks at 2 columns and answers yes or no (guessed from the data)
round   1/300  wrong by 0.7002
round  30/300  wrong by 0.5606
...
round 300/300  wrong by 0.0189
```

Read it out loud: the brain called "xor" thinks with 8 neurons, and learns to be wrong less. That's all.

In this book, the variable that holds a brain is called `bro`: it's short, and it's your buddy. Call yours whatever you like.

And ask it:

```python
bro.guess(x)        # [False, True, True, False]
bro.guess([1, 0])   # True
```

`guess` answers in the brain's own words. A yes/no brain says `True` or `False`, not `0.9437`. Give it one example, and you get one answer; give it a list of examples, and you get a list of answers.

## What the brain figured out

Look at the first line it printed. The brain had to answer two questions you didn't ask, so it **guessed them from the data**, and told you what it guessed:

- **what does it look at?** Each example is 2 numbers: 2 columns.
- **what does it answer?** The answers are only 0s and 1s: yes or no.

You can also say it yourself. This brain is exactly the same as the first one (same numbers, same results):

```python
sb.same_luck(0)
bro = sb.Brain("xor")
bro.looks_at(sb.columns(2))
bro.thinks_with(sb.neurons(8))
bro.answers(sb.yes_or_no())
```

That's the long version. The short one, `thinks_with(8)`, is a shortcut for `thinks_with(sb.neurons(8))`. Saying things yourself is useful when the brain can't guess, or when you want to check the brain before it sees any data. Let's look inside:

```python
bro.show_me_inside()
```

```
brain "xor": looks at 2 columns, answers yes or no

     layer                                        gives  numbers
  1  neurons(8, inputs=2, then=ignore_negatives)  8           24
  2  neurons(1, inputs=8, then=squash01)          1            9

  33 numbers to learn, 132 bytes
  judged by yes_no_surprise, learns like smart_steps
```

You asked for one layer, and there are two. `answers(sb.yes_or_no())` added the last one: 1 neuron with `squash01`, for a chance of "yes" between 0 and 1. It also picked the judge, `yes_no_surprise`, the right one for yes/no questions (chapter 3).

The "numbers" column counts what each layer learns: the first one has 2 × 8 weights and 8 biases, so 24. In total, 33 numbers of 4 bytes each.

Then train it with `bro.be_wrong_less(x, [0, 1, 1, 0], times=300)`, as before: it's the same `be_wrong_less` as in chapter 3, as a method of the brain. (The answers can be a simple list like `[0, 1, 1, 0]`: the brain turns them into one answer per row by itself.)

## What does it look at?

`looks_at` says what **one** example looks like:

| Description | Shortcut | One example is | Shape |
|---|---|---|---|
| `sb.columns(8)` | `8` | a row of 8 numbers, like a line of a table | `(8,)` |
| `sb.image(28, 28)` | `(28, 28)` | a gray image, 28 rows of 28 pixels | `(28, 28)` |
| `sb.image(32, 32, colors=3)` | `(32, 32, 3)` | a color image (red, green, blue) | `(32, 32, 3)` |

Text will come in chapter 11, with brains that talk.

With this, the brain checks every example it gets:

```python
bro.guess([1, 2, 3])
```

```
WrongShapeError: brain "xor" looks at 2 columns, but got one example of shape (3,), instead of (2,).
  try: check the example, or change bro.looks_at()
```

Without `looks_at`, the brain guesses it the first time it learns, from the shape of the examples.

## What does it think with?

`thinks_with` takes layers, in order: the ones from chapter 2. A number is a shortcut for that many neurons:

```python
bro.thinks_with(16, 16)          # the same as:
bro.thinks_with(sb.neurons(16), sb.neurons(16))
```

The long form is there when you want something else than the defaults, like `sb.neurons(16, then=sb.squash01)`.

Calling it again adds more layers after the first ones. A brain can even think with nothing at all: then it's just its answer layer.

For images, remember that neurons want one line of numbers per example: start with `sb.flatten()`.

```python
digits = sb.Brain("digits")
digits.looks_at(sb.image(28, 28))
digits.thinks_with(sb.flatten(), 128)
digits.answers(sb.one_of(10))
```

## What does it answer?

This is the question that decides the most. Each kind of answer chooses three things: the last layer, the judge, and how `guess` reads the result.

| Answers | Last layer | Judge | `guess` gives |
|---|---|---|---|
| `sb.yes_or_no()` | 1 neuron, `squash01` | `yes_no_surprise` | `True` or `False` |
| `sb.one_of(3)` | 3 neurons, no activation | `surprise` | the choice: `0`, `1` or `2` |
| `sb.one_of("cat", "dog")` | 2 neurons, no activation | `surprise` | the name: `"cat"` |
| `sb.some_of("cat", "dog")` | 2 neurons, `squash01` | `yes_no_surprise` | the names that apply: `["cat", "dog"]` |
| `sb.a_number()` | 1 neuron, no activation | `squared_error` | a number: `18.49` |

`some_of` is for questions with several right answers at once: a photo can show a cat *and* a dog. Each choice becomes its own yes/no question.

Names have a shortcut: `bro.answers("cat", "dog")` is `bro.answers(sb.one_of("cat", "dog"))`.

### When the brain guesses

Without `answers()`, the brain guesses from the answers it learns from, and says so:

| The answers are | The brain answers |
|---|---|
| names: `"cat"`, `"dog"`... | `one_of` these names, in alphabetical order |
| lists of names: `["cat", "dog"]`, `[]`... | `some_of` these names |
| only 0 and 1, or `True` and `False` | `yes_or_no` |
| other numbers: `1.5`, `32`, `-4`... | `a_number` |

One case is a real puzzle: `[0, 1, 2, 3]`. Are those choices (digit 0, digit 1...) or amounts (0 cats, 1 cat...)? The brain won't toss a coin:

```
NoAnswerError: the answers are the whole numbers 0 to 3: choices, or amounts? the brain won't guess.
  try: bro.answers(sb.one_of(4)) for choices, or bro.answers(sb.a_number()) for amounts
```

### Example: three zones, with names

Remember the three zones from chapter 3? With `sb.Brain`, the zones can have names, and the answers too:

```python
import random
random.seed(0)

points, zones = [], []
for _ in range(300):
    x, y = random.uniform(-1, 1), random.uniform(-1, 1)
    points.append([x, y])
    zones.append("top" if y > 0.3 else "left" if x < 0 else "right")

sb.same_luck(0)
bro = sb.Brain("zones")
bro.thinks_with(16)
bro.answers("top", "left", "right")

bro.be_wrong_less(points, zones, times=100, bite_size=32)
```

```
round   1/100  wrong by 1.3371
...
round 100/100  wrong by 0.0283
```

Exactly the same numbers as in chapter 3: it's the same brain. But this time, no `then=None` to remember, no judge to choose, and the answers are words. (Without `answers(...)`, the brain would have guessed the names too, in alphabetical order: left, right, top.)

```python
bro.guess([0.5, -0.5])                 # 'right'
bro.guess([[0, 0.9], [-0.7, -0.2]])    # ['top', 'left']
```

And if an answer isn't one of the choices, the brain says so:

```
BadDataError: "middle" is not one of the choices.
  try: the choices are: top, left, right
```

### Example: a thrown ball

You throw a ball straight up. After `t` seconds, it's `20t - 5t²` meters high: it goes up, slows down, and falls back. Can a brain learn this curve from examples alone?

```python
times = [[t / 10] for t in range(41)]               # from 0 to 4 seconds
heights = [20 * t - 5 * t * t for [t] in times]

sb.same_luck(0)
ball = sb.Brain("ball")
ball.looks_at(1)
ball.thinks_with(16, 16)
ball.answers(sb.a_number())

ball.show_me_inside()
```

```
brain "ball": looks at 1 column, answers a number

     layer                                          gives  numbers
  1  neurons(16, inputs=1, then=ignore_negatives)   16          32
  2  neurons(16, inputs=16, then=ignore_negatives)  16         272
  3  neurons(1, inputs=16, then=None)               1           17

  321 numbers to learn, 1.3 KB
  judged by squared_error, learns like smart_steps
```

```python
ball.be_wrong_less(times, heights, times=200, bite_size=8)
```

```
round   1/200  wrong by 180.6457
round  20/200  wrong by 61.7529
...
round 200/200  wrong by 0.2875
```

```python
round(ball.guess([2.55]), 1)   # 18.4
```

The examples go 2.5, 2.6... so 2.55 seconds is new to the brain. The right answer is `20 × 2.55 - 5 × 2.55² = 18.49`: very close. The brain never saw the formula. It found the curve from 41 points.

## Choosing the settings

The options of `be_wrong_less` from chapter 3 are still there. Those you change once per training stay in the call:

```python
bro.be_wrong_less(x, answers, times=50, step=0.001, carefully=True, bite_size=32, quiet=True)
```

The others describe how the brain learns, so they're said once, like the rest of the brain:

```python
bro.learns_like("plain_steps")      # instead of "smart_steps"
bro.calm_down(1.0)                  # limit the blame (chapter 3)
bro.slow_down_over_time()           # shrink the steps until the end
bro.stop_when_bored(patience=5)     # stop after 5 rounds without progress
```

And the judge? `answers()` chooses it. You can choose another one with `bro.judged_by(...)`, but smolbrain refuses judges that make no sense for the answer:

```python
bro = sb.Brain("zones")
bro.answers(sb.one_of("top", "left", "right"))
bro.judged_by("squared_error")
```

```
WrongJudgeError: squared_error can't judge a brain that answers one of: top, left, right.
  try: judged_by("surprise"), or leave judged_by() out: the brain picks the right judge itself
```

Every training is added to `bro.history`, so you can see the whole story, even across several calls to `be_wrong_less`.

## Forgetting on purpose

A brain with a lot of numbers can do something annoying: instead of learning the rule, it **learns the examples by heart**. It's perfect on the examples it has seen, and bad on new ones. Like a student who memorized last year's test answers without understanding them.

A strange trick fixes a lot of this: during learning, hide some neurons at random, different ones at every step.

```python
bro = sb.Brain("forgetful")
bro.looks_at(2)
bro.thinks_with(16)
bro.forget_on_purpose(0.2)          # hide 20% of the neurons above, at random
bro.answers(sb.yes_or_no())
```

Why does it work? If any neuron might be missing, no neuron can count on another one to remember a detail. The brain has to learn things that many neurons agree on: real patterns, not one example's quirks. (Its serious name is *dropout*.)

It only happens **during learning**. When the brain answers, it uses all its neurons, and the same question always gets the same answer.

`forget_on_purpose` adds a layer like the others. It shows up in `show_me_inside()`, with 0 numbers to learn:

```
     layer                                         gives  numbers
  1  neurons(16, inputs=2, then=ignore_negatives)  16          48
  2  forget_on_purpose(0.2)                        16           0
  3  neurons(1, inputs=16, then=squash01)          1           17
```

To see whether a brain memorized instead of learning, you need examples it has never seen: that's chapter 6.

## When it goes wrong

smolbrain checks what you give it, and says what to try:

```python
bro = sb.Brain("xor")
bro.thinks_with(8)
bro.guess([0, 1])
```

```
NoAnswerError: brain "xor" knows how to look and think, but not what to answer.
  try: bro.answers(sb.one_of(10)), sb.yes_or_no() or sb.a_number()
```

```python
bro.thinks_with(sb.squash01)
```

```
WrongThingError: thinks_with() needs layers, got <function squash01 at 0x...>.
  try: activations go inside neurons: sb.neurons(16, then=sb.squash01)
```

`WrongThingError` means "this is the wrong kind of thing": a function instead of a layer, a number instead of `sb.columns(...)`. Forget the brackets, `bro.thinks_with(sb.Flatten)`, and it tells you to write `sb.flatten(...)`.

::: tip Coming from Keras or PyTorch?
`sb.Brain` is also `sb.Model`, `forget_on_purpose` is dropout (`sb.Dropout`), `show_me_inside` is `summary()`, and `guess` is `predict`. `bro.be_wrong_less` is `fit`, with the loss chosen from the output.
:::

## Under the hood

The code is in [`src/smolbrain/brain/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/brain):

- [`bro.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/bro.py): `Brain`. It's a `sb.Layer`, like the ones you wrote in chapter 3. Its `think` is a simple loop:

  ```python
  for layer in [*self.layers, self.answer_layer]:
      x = layer(x)
  ```

  And `bro.be_wrong_less(...)` calls the chapter 3 `sb.be_wrong_less(bro, ...)`, with the judge from `answers()`. Nothing new to learn: the brain only puts together what you already know.

- [`outputs.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/outputs.py): one small class per kind of answer. Each one knows its last layer, its judge, how to prepare the right answers (names into choice numbers, a list into a column) and how to read the outputs back (`read`). At the bottom, `answers_from_data` holds the guessing rules: a few readable lines.
- [`inputs.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/inputs.py): `columns` and `image`. They're just a shape and its description in words.
- [`layers/structural.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/structural.py): `forget_on_purpose`. It multiplies by random 0s and 1s, and makes the kept numbers a bit bigger so the total stays about the same. `be_wrong_less` turns on `learning_mode()`, so that it only forgets while learning.

## Try it

**1.** Rebuild the Celsius to Fahrenheit converter of chapter 3 (`F = 1.8 × C + 32`) as an `sb.Brain`. How many layers does it need in `thinks_with`?

::: details Answer
None: the answer layer is enough, since one neuron without activation computes `weight × C + bias`. And no `answers()` either: 32, 50, 68... are numbers, so the brain guesses `a_number`.

```python
sb.same_luck(0)
converter = sb.Brain("converter")

converter.be_wrong_less([[0], [10], [20], [30], [40]], [32, 50, 68, 86, 104],
                        times=2000, step=0.5, quiet=True)
converter.guess([100])   # 212.0
```

`show_me_inside()` shows 2 numbers to learn: one weight and one bias.
:::

**2.** Change the XOR brain so it answers `"same"` or `"different"` instead of yes or no. What changes in `show_me_inside()`?

::: details Answer
```python
bro.answers("same", "different")
bro.be_wrong_less(x, ["same", "different", "different", "same"], times=300)
bro.guess(x)   # ['same', 'different', 'different', 'same']
```

The last layer now has 2 neurons without activation (one score per choice) instead of 1 with `squash01`, so 42 numbers instead of 33. And the judge is `surprise` instead of `yes_no_surprise`.
:::

**3.** On the brain of exercise 2, try `bro.judged_by("yes_no_surprise")`. What happens, and why?

::: details Answer
`WrongJudgeError`. `yes_no_surprise` expects one chance of "yes" between 0 and 1 per example. This brain gives two raw scores, one per choice: the judge wouldn't understand them. For one choice among several, the judge is `surprise`.
:::

## Recap

- `sb.Brain("name")`, `thinks_with(16)`, `be_wrong_less(x, y)`: a whole brain in three lines. It guesses what it looks at and what it answers from the data, and says so.
- `looks_at`, `thinks_with` and `answers` say it yourself, with shortcuts: `looks_at(2)`, `thinks_with(16, 16)`, `answers("cat", "dog")`.
- `answers()` chooses the last layer, the judge, and the words of `guess`: `yes_or_no`, `one_of`, `some_of`, `a_number`. Choices can have names.
- `show_me_inside()` shows the layers, how many numbers each one learns, and the size.
- `bro.be_wrong_less(inputs, answers)` trains, `bro.guess(x)` answers.
- `forget_on_purpose(0.2)` hides neurons at random during learning, so the brain learns rules instead of examples.

**Next:** in [chapter 5](./05-data), the brain learns from real data: tables, files, and datasets you can download, with `bro.here_is_stuff(...)`.
