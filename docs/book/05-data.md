# 5. What the brain learns from

**Serious names:** datasets, data loaders, train/test split, normalization.

Until now, every example was typed by hand: 4 lines for XOR, a few dozen points for the zones. Real brains learn from thousands of examples, sometimes millions, and they come from files: tables, images, text.

This chapter is about data: where to get it, how to look at it, and how to give it to a brain without fooling yourself.

**You will learn:**

- what a **dataset** is, and how to look inside one;
- the datasets that come with smolbrain, from 150 flowers to 60,000 handwritten digits;
- how to load your own data, from lists or from a CSV file;
- why you must always **keep some examples for later**;
- what to do when numbers are missing, or of very different sizes.

## A dataset

A dataset keeps the examples and their right answers together, with what they mean. smolbrain comes with a few. The smallest is the most famous dataset in the world: 150 iris flowers, measured by hand in 1936.

```python
import smolbrain as sb

flowers = sb.datasets.flowers()
flowers   # Dataset("flowers": 150 examples of 4 columns, answers one of: setosa, versicolor, virginica)
```

Before giving data to a brain, **always look at it**. Most mistakes in machine learning are in the data: the wrong column used as the answer, prices in cents instead of dollars, images upside down. `sb.peek` shows the first examples:

```python
sb.peek(flowers, 5)
```

```
flowers: 150 examples of 4 columns, answers one of: setosa, versicolor, virginica

  sepal_length  sepal_width  petal_length  petal_width  ->  kind
           5.1          3.5           1.4          0.2  ->  setosa
           4.9            3           1.4          0.2  ->  setosa
           4.7          3.2           1.3          0.2  ->  setosa
           4.6          3.1           1.5          0.2  ->  setosa
             5          3.6           1.4          0.2  ->  setosa
```

Each flower is 4 measures in centimeters (the length and width of two kinds of petals), and its kind: one of 3.

## Keep some for later

Here is the trap. A brain with enough numbers can learn its examples **by heart**. Ask it about those same examples, and it's perfect. Ask it about a new flower, and it may be lost. If you test a brain on the examples it learned from, you're grading a student with the exact questions they studied.

So before learning, put some examples aside, and don't show them to the brain:

```python
sb.same_luck(0)
learning, later = sb.split(flowers, keep_for_later=0.2)
```

```
learning   # Dataset("flowers": 120 examples of 4 columns, ...)
later      # Dataset("flowers": 30 examples of 4 columns, ...)
```

`split` shuffles the flowers first (they're sorted by kind in the file: without shuffling, the last 30 would all be virginica), then keeps 20% for later.

Now give the brain its data with `here_is_stuff`, and train it. `be_wrong_less` needs nothing else:

```python
bro = sb.Brain("flowers")
bro.thinks_with(16)
bro.here_is_stuff(learning)
bro.be_wrong_less(times=100)
```

```
brain "flowers" looks at 4 columns and answers one of: setosa, versicolor, virginica (from the flowers data)
round   1/100  wrong by 2.2701
round  10/100  wrong by 0.9061
...
round 100/100  wrong by 0.1858
```

The dataset told the brain what it answers: no guessing needed. Now the real test, on the 30 flowers it never saw:

```python
guesses = bro.guess(later)
right = sum(g == r for g, r in zip(guesses, later.right_answers()))
print(f"{right} right out of {len(later)}")   # 30 right out of 30
```

`right_answers()` gives the right answers in the same words as `guess`: here, the names of the kinds. 30 out of 30, on flowers it had never seen: it really learned. (Chapter 6 will do this counting for you, and much more.)

```python
bro.guess([5.1, 3.5, 1.4, 0.2])   # 'setosa'
bro.guess([6.5, 3.0, 5.5, 2.0])   # 'virginica'
```

## Your own data

### From lists

If your data is already in Python, `sb.from_lists` makes a dataset of it. Names become choices, in alphabetical order:

```python
data = sb.from_lists([[0, 0], [0, 1], [1, 0], [1, 1]], ["same", "different", "different", "same"])
data   # Dataset("data": 4 examples of 2 columns, answers one of: different, same)
```

### From a CSV file

A CSV file is a table saved as text: a first line with the names of the columns, then one example per line. Every spreadsheet can save one. Here is `weather.csv`: did I go outside, depending on the weather?

```
sun_hours,rain_mm,temperature,went_outside
9,0,24,yes
1,14,9,no
6,2,18,yes
0,25,7,no
8,1,21,yes
2,8,12,no
7,0,15,yes
3,10,20,no
5,3,16,yes
1,0,4,no
```

`sb.from_csv` needs the file, and the name of the column the brain must learn to give:

```python
weather = sb.from_csv("weather.csv", answer="went_outside")
weather   # Dataset("weather": 10 examples of 3 columns, answers one of: no, yes)
```

```python
sb.same_luck(0)
bro = sb.Brain("outside")
bro.thinks_with(sb.make_it_fair(), 8)
bro.be_wrong_less(weather, times=100, quiet=True)

bro.guess([7, 0, 22])    # 'yes': sunny, dry, warm
bro.guess([0, 20, 10])   # 'no': rainy and cold
```

(`sb.make_it_fair()` is explained just below.) Columns you don't want can be left out with `ignore=["column", ...]`. A column of words can't go into a brain as it is: `from_csv` tells you which one, and suggests leaving it out.

## Fair numbers

Let's try something harder: house prices. `sb.datasets.houses()` is 20,640 districts of California, in 1990. It's downloaded the first time (1.4 MB), then kept on your computer.

```python
houses = sb.datasets.houses()
sb.peek(houses, 3)
```

```
houses: 20,640 examples of 8 columns, answers a number

  longitude  latitude  housing_median_age  total_rooms  total_bedrooms  population  households  median_income  ->  price
    -122.23     37.88                  41          880             129         322         126         8.3252  ->  4.526
    -122.22     37.86                  21         7099            1106        2401        1138         8.3014  ->  3.585
    -122.24     37.85                  52         1467             190         496         177         7.2574  ->  3.521
```

The price is in hundreds of thousands of dollars: `4.526` means $452,600. Let's train:

```python
sb.same_luck(0)
learning, later = sb.split(houses, keep_for_later=0.2)

bro = sb.Brain("prices")
bro.thinks_with(64, 64)
bro.be_wrong_less(learning, times=20)
```

```
BadDataError: example 5 (counting from 0) has a missing value in "total_bedrooms".
  try: start with sb.make_it_fair(fill_missing=True): bro.thinks_with(sb.make_it_fair(fill_missing=True), ...)
```

Some districts have no number of bedrooms: the cell was empty in the file. A brain can't compute with "nothing": one missing number would turn every result into nonsense. So smolbrain stops, says where, and suggests a fix.

But there's a second, quieter problem in this table. Look at the sizes: `total_rooms` is in the thousands, `median_income` is around 8. The blame of each weight grows with the size of its input: the big columns get thousands of times more blame, and the brain spends all its effort on them, even when the small ones matter more. Here, the income is the best clue to the price!

`sb.make_it_fair()` fixes both problems. It's a layer that goes **first**:

- before learning, it looks at all the learning data once, and notes the average and the usual spread of each column;
- then, it moves every column around 0, with a spread of 1. A district with "a lot more rooms than usual" and one with "a lot more income than usual" now get numbers of the same size;
- with `fill_missing=True`, a missing value is replaced by the column's average.

```python
bro = sb.Brain("prices")
bro.thinks_with(sb.make_it_fair(fill_missing=True), 64, 64)
bro.be_wrong_less(learning, times=20)
```

```
brain "prices" looks at 8 columns and answers a number (from the houses data)
round  1/20  wrong by 0.5158
round  2/20  wrong by 0.3704
...
round 20/20  wrong by 0.2904
```

How wrong is it on the districts kept for later?

```python
bro.how_wrong(later)   # 0.2928
```

About as wrong as on the ones it learned from: it didn't learn them by heart. And because `make_it_fair` is a layer, **the brain remembers the scale**. You can give it raw numbers, like the first district of the table:

```python
bro.guess([-122.23, 37.88, 41, 880, 129, 322, 126, 8.3252])   # 3.63, so $363,000
```

The real price was $452,600: not perfect, but in the right area. (The scale was learned on the learning data only. That matters: if `make_it_fair` had also seen the examples kept for later, a little of the test would have leaked into the learning.)

## 60,000 digits

Time for a big one. `sb.datasets.digits()` is 60,000 handwritten digits, scanned at 28 x 28 pixels. It's downloaded the first time (10 MB). Its name in the rest of the world is **MNIST**: almost every deep learning course starts here.

```python
digits = sb.datasets.digits()
digits   # Dataset("digits": 60,000 examples of 28 x 28 images, answers one of 10 choices)
```

`peek` draws images with characters, darker to brighter: ` .:-=+*#%@`.

```python
sb.peek(digits, 4)
```

```
             ...=+*.*@@=                     :%@@@%                               :%.                          =@@:
       :%@@@@@@@@@%*@@#:                   :%@@@%%@@=             =*              +#.                         =@@@:
       .%@@@@@#*@@                       :%@@@@@@-#@*             %*             *@*                        :%@@#.
           +@#                         .*@@@* -=.  @@*           =@*            .%@:                       .@@@#
            #@%*=                     :@@%-..      @@#           *@=          -*@@%.                      =@@@=
             -%@@@+.                 -@@#          @@#           *@%###@@@%#@@%*@@.                     .@@@#.
               .-@@@:                -@%.        +@@#             =*****-:     *@%                     :%@@@.
            .+%@@@@#                 -@%      =%@@*                            *@:                     @@@#
        .:%@@@@@@#-                  -@@@%%@@@@%*:                             *@-                   :%@@@.
    :*%@@@@@@#-                      .#@@@@@%+                                 *@+                   :@@%
    +@@@#++.                                                                   -@+                   .#@%

            -> 5                           -> 0                           -> 4                           -> 1
```

Each image is 28 x 28 numbers, from 0 (black) to 1 (white). The brain needs one line of numbers per example: `sb.flatten()` first (chapter 2).

```python
sb.same_luck(0)
learning, later = sb.split(digits, keep_for_later=0.2)

bro = sb.Brain("digits")
bro.thinks_with(sb.flatten(), 128)
bro.here_is_stuff(learning)
bro.be_wrong_less(times=3)
```

```
brain "digits" looks at 28 x 28 images and answers one of 10 choices (from the digits data)
round 1/3  wrong by 0.2505
round 2/3  wrong by 0.1639
round 3/3  wrong by 0.1463
```

This one takes a little while: about 20 seconds on a laptop. With 48,000 examples, the brain learns from bites of 32 by itself (chapter 3): that's 1,500 steps per round. (Above 1,000 examples, it always does. You can choose another size with `bite_size=`.)

```python
right = sum(g == r for g, r in zip(bro.guess(later), later.right_answers()))
print(f"{right} right out of {len(later)}")   # 11448 right out of 12000
```

**95.4%** of digits it had never seen, after 3 rounds, with one layer of 128 neurons. That's the brain of chapter 2, fed with a lot of data.

::: tip The official test set
The people who made MNIST kept 10,000 other digits apart, so everyone tests their brains on the same ones: `sb.datasets.digits(test_set=True)`. To compare your brain with others, use those.
:::

## The datasets

| Dataset | What it is | Examples | Answers | Size |
|---|---|---|---|---|
| `sb.datasets.flowers()` | 4 measures of iris flowers | 150 | one of 3 kinds | comes with smolbrain |
| `sb.datasets.houses()` | districts of California, in 1990 | 20,640 | a price | 1.4 MB |
| `sb.datasets.digits()` | handwritten digits, 28 x 28 | 60,000 | one of 10 digits | 10 MB |
| `sb.datasets.clothes()` | pictures of clothes, 28 x 28 | 60,000 | t-shirt, trousers, sneaker... | 26 MB |

Downloads happen once, and are kept in `~/.cache/smolbrain`. smolbrain checks each file's fingerprint: if a download is damaged, it's thrown away instead of silently teaching your brain garbage.

Credits: flowers by R. A. Fisher (1936, UCI Machine Learning Repository); houses by R. K. Pace and R. Barry (1997, StatLib), in the version of A. Géron's *Hands-On Machine Learning*; digits from MNIST, by Y. LeCun, C. Cortes and C. Burges; clothes from Fashion-MNIST, by Zalando Research.

Images in your own folders will come in chapter 8, with brains that see; text in chapter 11, with brains that talk.

::: tip Coming from PyTorch, Keras or pandas?
`sb.split` is `train_test_split`, `sb.peek` is `head()` (also `sb.head`), `sb.from_csv` is `read_csv` (also `sb.read_csv`), `sb.make_it_fair()` is a `Normalization` layer (also `sb.Normalization`), with `get_to_know` as `adapt`. `bro.here_is_stuff(data)` then `bro.be_wrong_less()` is `model.fit(x, y)`.
:::

## Under the hood

The code is in [`src/smolbrain/data/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/data):

- [`dataset.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/dataset.py): `Dataset`, `from_lists`, `split` and `shuffle`. A dataset is two `Numbers` (inputs and answers) and a few words about them. `split` is three lines: shuffle the positions, cut, `pick` both parts.
- [`loaders.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/loaders.py): `from_csv`, with Python's own `csv` module. An empty cell becomes `NaN`, "not a number": the computer's way to write "missing".
- [`peek.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/peek.py): the tables and the drawings. Two rows of pixels make one line of characters, because a character is about twice as tall as it is wide.
- [`datasets/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/data/datasets): where each dataset comes from, how it's downloaded and checked, and how the MNIST files are read. Each image file starts with a few numbers that say its shape, then one byte per pixel.
- [`layers/scaling.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/scaling.py): `make_it_fair`. Its heart is one line, `(x - average) / spread`. Before training, `be_wrong_less` calls `get_to_know(inputs)` on every layer that needs to see the data first.

## Try it

**1.** Train the flowers brain on **all** 150 flowers, and count how many it gets right on all 150. Then do it the honest way, as in this chapter. Why is the first number not trustworthy?

::: details Answer
With `sb.same_luck(0)` and 100 rounds, it gets 146 right out of 150 on the flowers it learned from.

On the examples it learned from, a brain is graded on questions it has already seen. A brain that learned them by heart would get a perfect score and be useless on new flowers. Only the examples kept for later tell you how it will do in real life. (Here, the brain learned well: it also gets 30 out of 30 on the flowers kept for later. But you can only know that by testing them.)
:::

**2.** Load `sb.datasets.clothes()`, peek at a few pictures, then train the same brain as for the digits (3 rounds). How many does it get right on `sb.datasets.clothes(test_set=True)`?

::: details Answer
```python
clothes = sb.datasets.clothes()
sb.peek(clothes, 4)

sb.same_luck(0)
bro = sb.Brain("clothes")
bro.thinks_with(sb.flatten(), 128)
bro.be_wrong_less(clothes, times=3)

test = sb.datasets.clothes(test_set=True)
right = sum(g == r for g, r in zip(bro.guess(test), test.right_answers()))
print(f"{right} right out of {len(test)}")   # 8478 right out of 10000
```

About 85%: harder than digits. A shirt and a t-shirt, at 28 x 28 pixels, look a lot alike. And the answers are names: `bro.guess(...)` says `'sneaker'`, not `7`.
:::

**3.** In the houses brain, guess the first district again, but with its number of bedrooms missing: `float("nan")` instead of `129`. Why does the guess change?

::: details Answer
```python
bro.guess([-122.23, 37.88, 41, 880, float("nan"), 322, 126, 8.3252])   # 2.91
```

`make_it_fair(fill_missing=True)` replaces the missing value with the average number of bedrooms of the learning districts: about 540. But this district only has 880 rooms in total! 540 bedrooms out of 880 rooms is a strange district, and the brain's guess goes down. Filling in is better than nothing, but it's a guess, not the truth.
:::

## Recap

- A **dataset** keeps examples and answers together. `sb.peek(data)` shows them: always look before learning.
- `sb.datasets.flowers()`, `houses()`, `digits()`, `clothes()` are ready to use. Your own data: `sb.from_lists(inputs, answers)` or `sb.from_csv(file, answer="column")`.
- `learning, later = sb.split(data, keep_for_later=0.2)`: never test a brain on what it learned from.
- `bro.here_is_stuff(learning)`, then `bro.be_wrong_less(times=...)`. Above 1,000 examples, the brain learns in bites of 32.
- `sb.make_it_fair()` as the first layer puts every column on the same scale, and remembers it. `fill_missing=True` fills in missing values.

**Next:** in chapter 6, the brain proves itself. `bro.prove_it(later)` counts what it gets right, `bro.where_it_fails(later)` shows what it confuses, and `bro.show_progress()` draws how its learning went.
