# 6. Did it really learn?

**Serious names:** evaluation, accuracy, confusion matrix, overfitting.

At the end of chapter 5, the digits brain got 95.4% of new digits right. That's one number. It doesn't say which digits it gets wrong, how sure it was, what it looks at, or whether it would do better with more rounds or fewer.

A brain is a pile of numbers nobody wrote by hand. You can't read them. But you can **question** it, like a teacher checking a student's work. This chapter is about those questions.

**You will learn:**

- how to give a brain a score that means something, with `prove_it`;
- how sure it is of each answer, with `how_sure`;
- what it confuses, and its worst mistakes;
- what it looks at, inside an image;
- how to see a brain **memorize** instead of learning, and what to do about it;
- how to ask it why it made the choices it made by itself.

We start from the digits brain of chapter 5:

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

## Prove it

```python
bro.prove_it(later)
```

```
right 11,448 times out of 12,000: 95.4%
(always answering 1 would be right 11.1% of the time)
```

The first line is the score: the share of right answers. Its serious name is **accuracy**.

The second line is there to keep the score honest. It's what a **lazy brain** would get: a brain that learned nothing, and always gives the most common answer. Here, 1 is the most common digit, and always saying 1 would be right 11.1% of the time. Our brain does much better.

Why bother? Because a score alone can fool you. Imagine a brain that spots a rare illness, present in 1 person out of 100. A brain that always says "healthy" is right 99% of the time, and completely useless. If your brain doesn't beat the lazy brain by a lot, it hasn't learned much.

`prove_it` also returns what it found, to use in your own code:

```python
proof = bro.prove_it(later, quiet=True)
proof.score     # 0.954
proof.right     # 11448
```

For a brain that answers numbers, `prove_it` says how far off it is, on average, and compares with a brain that always answers the average. Here it is on the houses brain of chapter 5, the one with `make_it_fair`, called `prices` here, and its districts kept for later, `later_houses`:

```python
prices.prove_it(later_houses)
```

```
off by 0.3749 on average, on 4,128 examples
(always answering the average, 2.076, would be off by 0.9269)
```

Prices are in hundreds of thousands of dollars: the brain is off by about $37,000 on average. A brain that always guesses the average price would be off by $93,000.

## How sure?

`guess` gives one answer. `how_sure` gives **every** answer, with how sure the brain is of each:

```python
bro.how_sure(later.example(0))
```

```
100.0% 1, and 9 others below 0.1%
```

`later.example(0)` is the first example kept for later. This one is an easy 1. Here is a harder one, example 10:

```python
bro.how_sure(later.example(10))
```

```
74.2% 6, 16.2% 5, 8.5% 8, 0.8% 0, 0.1% 1, 0.1% 2, and 4 others below 0.1%
```

The brain says 6, and it's right. But it's only 74% sure: it hesitates with a 5 and an 8. That's useful to know. A brain that's 74% sure could ask a human to check. A brain that's 100% sure... can still be wrong, as we'll see.

These are the shares of chapter 2: `into_percentages` turns the last layer's scores into shares that add up to 100% (its serious name: *softmax*).

## Where it fails

```python
bro.where_it_fails(later)
```

```
           guessed
              0     1     2     3     4     5     6     7     8     9
it was  0   1188     .     .     .     1     1     2     .    10    15
        1      .  1323     5     .     2     .     .     2     2     .
        2      8     5  1066     2     4     1     6    11    18     2
        3      3     7    22  1134     3     6     1    12    26     5
        4      2     6     6     .  1085     1     4    10     2    32
        5      8     4     1    35     .  1052     8     5    10    13
        6     11     3     2     .     2     6  1153     .     4     1
        7      2     5    11     1     2     .     .  1186     1    22
        8      4    12     5    15     4    13     5     3  1094    38
        9      2     3     1    12    12     2     .    13     6  1167

most confused:
  8 taken for 9: 38 times
  5 taken for 3: 35 times
  4 taken for 9: 32 times
```

Read it line by line. The line "it was 4" says: of all the real 4s, the brain said "4" 1,085 times, "9" 32 times, "7" 10 times... The big numbers on the diagonal are the right answers. Everything else is a mistake, and `.` means zero.

The mistakes make sense: an 8 and a 9 both have a loop on top. A 4 with its top closed looks like a 9. Its serious name is the **confusion matrix**: a table of what's confused with what.

This table tells you what to fix. If the brain mixes up 4s and 9s, give it more 4s and 9s, or a brain that sees shapes better (chapter 8).

## The worst guesses

The table counts mistakes. `worst_guesses` shows them: the wrong answers the brain was the **most sure** of.

```python
worst = bro.worst_guesses(later, 3)
```

```
     -----:  :--=@@@=                                                   ...=*@@@@@@@=
    -@@@@@@@@@@@@@@@%                      -@.   #-                 -%@@@@@@@@@@%==:
     .==*@@@@@%#@@%:                      -@%.  =@-                *@@%@@@@@@@@@@@@@+
               +@@@@%                    +%+   .%%                 @@@@@@@%=.     -@@*
                .+%@%                  :%@@@@@#@@%####@@%          :###=:          %@@
                :@@@%                #@@%+:...-@-     ...         *@=             =@@%
              .#@@@%:                @@.      ##                  @@@#-.       -%@@@+
            :+@@@@*                          .@.                   *@@@@@@@@@@@@@%=
          *@@@@@*.                                                     .=+++++=.
         .@@@@*
          +@-.
       said 7, was 3                  said 2, was 4                  said 0, was 5
         100% sure                      100% sure                      100% sure
```

Look at them, and be honest: would you have done better? The "3" looks a lot like a 7. The "5" looks like a 0. Some mistakes are the brain's fault. Some are the data's: a person wrote a strange digit, or the right answer itself is wrong. Looking at the worst guesses is how you find out which.

And notice the "100% sure". A brain can be completely sure, and completely wrong. Sureness is not truth.

`worst_guesses` returns a dataset, so you can look closer: `sb.peek(worst)`, or `bro.how_sure(worst)`.

## What it looks at

Which part of the image made the brain say what it said? `what_it_looks_at` uses the trick of chapter 1: ask for the answer, then find who to blame. This time, the blame goes all the way back to the **pixels**.

```python
bro.what_it_looks_at(later.example(10))
```

```
the brain answers 6. what mattered most for that answer:

             *@@@@*:                         .--:=.
           .#@@@#::*+                        %%:
          .%@@%.                            =-
         .%@@#.                            @%
        .@@@-                            :+-
        .@@*:                          .=-:
        .@@@@@@*:                      .+==. .
         -@@#-*#%%%.                    ..-:  :=:=
           -@@@+::@@-                      .:- . #-
             :*@@#@@*                         :=- +
        the example                   what mattered
```

On the right: the ink that pushed the brain toward "6". It's mostly the long stroke on the left. The loop at the bottom, the part *you* would say makes it a 6, barely counts. That's why it hesitated with a 5: a 5 has a stroke on the left too.

This is how people found out that some brains "recognized" wolves by the snow in the background, or illnesses by the hospital's logo in the corner of the X-ray. A brain learns whatever works on its examples, not what you meant. `what_it_looks_at` lets you check. Its serious name is a **saliency map**.

## Memorizing

In chapter 5, we kept examples for later because a brain can learn its examples **by heart**. Let's watch it happen. Here is the same brain, with only 300 examples, and 60 rounds:

```python
sb.same_luck(0)
few = learning.pick(range(300))

crammer = sb.Brain("crammer")
crammer.thinks_with(sb.flatten(), 128)
crammer.be_wrong_less(few, times=60, check_with=later)
```

`check_with=later` is new. The brain does **not** learn from `later`. But after each round, it measures how wrong it is there too:

```
brain "crammer" looks at 28 x 28 images and answers one of 10 choices (from the digits data)
round  1/60  wrong by 2.3840 (2.0054 on the check data)
round  6/60  wrong by 0.4315 (0.6859 on the check data)
round 12/60  wrong by 0.1111 (0.5984 on the check data)
round 18/60  wrong by 0.0238 (0.6466 on the check data)
round 24/60  wrong by 0.0074 (0.7091 on the check data)
...
round 60/60  wrong by 0.0005 (0.7915 on the check data)
```

On its 300 examples, it gets better and better, almost perfect. On the check data, it gets better until round 12, then **worse**. `show_progress` draws it:

```python
crammer.show_progress()
```

```
wrong by
    2.38 |*
         |o
         | *
         |
         | o*
         |  o
         |   *ooo           oooooooooooooooooooooooooooooooooooooooooo
         |    ** ooooooooooo
         |      ****
0.000527 |          **************************************************
         +------------------------------------------------------------
          1                                                         60  round

* learning data   o check data
```

The two lines split. That's the picture of memorizing. Until round 12, the brain learned things that are true of all digits. After that, it learned things that are only true of *its* 300 digits: this one has a smudge here, that one is a bit tilted. That's useless on new digits, and even harmful. Its serious name is **overfitting**.

`prove_it` notices it on its own:

```python
crammer.prove_it(later)
```

```
right 10,001 times out of 12,000: 83.3%
(always answering 1 would be right 11.1% of the time)
MemorizedItWarning: 100.0% right on what it learned from, 83.3% on new examples: it memorized instead of learning.
  try: more examples first: for images, sb.mess_with_it() makes more. then forget_on_purpose(0.2), or a smaller brain
```

When you prove a brain on new examples, it also checks itself on the examples it learned from. If it's much better there (10 points or more), it warns you.

::: tip `show_progress(picture=True)`
The chart above is made of characters, so it works everywhere. For a real chart in a window, install matplotlib with `pip install "smolbrain[plot]"`, then `bro.show_progress(picture=True)`.
:::

## What to do about it

We tried the usual fixes, on the same 300 examples. Each line is measured on the 12,000 digits kept for later:

| What we tried | Rounds | Right on what it learned from | Right on new digits |
|---|---|---|---|
| 300 examples | 60 | 100% | 83.3% |
| 300, and `bro.forget_on_purpose(0.2)` | 60 | 100% | 84.0% |
| 300, and `bro.stop_when_bored(3)` | 13 | 99.0% | 82.4% |
| **3,000 examples** | 60 | 100% | **93.5%** |
| 48,000 examples (chapter 5) | 3 | | **95.4%** |

Three lessons, in order of importance:

1. **More examples beat every trick.** Ten times more examples: from 83% to 93.5%. A brain can't learn 3,000 digits by heart as easily as 300, so it has to learn what digits really look like.
2. **`forget_on_purpose`** (chapter 4) helps a little here. Forgetting part of its numbers at each step stops the brain from relying on any single pixel. It helps more with bigger brains and longer training.
3. **`stop_when_bored`** watches the check data when there is some, and stops when it stops improving. It didn't make the brain better, but it got the same result in 13 rounds instead of 60. Less time, same brain.

The general rule: the brain should be just big enough, train just long enough, on as many examples as you can find.

::: warning Check data is not test data
If you use `later` to choose the number of rounds, or the size of the brain, you've taught yourself something about `later`. Its score isn't completely honest anymore. Professionals keep **three** parts: one to learn from, one to check while choosing (`check_with`), and one they look at only once, at the very end (like `sb.datasets.digits(test_set=True)`).
:::

## Why?

The brain made decisions on its own: it guessed what it looks at, chose its judge, decided to learn in bites. `why` lists every decision, and the reason for it:

```python
crammer.why()
```

```
brain "crammer": what it decided, and why

- it looks at 28 x 28 images: the digits data says so.
- it answers one of 10 choices: the digits data says so.
- its last layer has 10 neurons without activation: that's what one of 10 choices needs.
- it's judged by surprise: the right judge for one of 10 choices.
- it learns like smart_steps: the default.
- it learns from all 300 examples at once: few enough.
- it trained 60 rounds: wrong by 2.3840 at first, 0.0005 at the end (0.7915 on the check data).
- on 12,000 examples, it was right 83.3% of the time.
```

smolbrain guesses a lot of things for you. That's only fair if it can tell you what it guessed. When something surprises you, start with `bro.why()`.

::: tip Coming from PyTorch, Keras or scikit-learn?
`bro.prove_it(data)` is `model.evaluate` (also `bro.evaluate`), with the accuracy as `proof.score`. `bro.how_sure` is `predict_proba` (also `bro.predict_proba`), and `bro.guess` is `predict` (also `bro.predict`). `bro.where_it_fails` is a confusion matrix (also `bro.confusion_matrix`), `bro.worst_guesses` is `bro.top_errors`, `bro.what_it_looks_at` is a saliency map (also `bro.saliency_map`), `bro.show_progress` is `bro.plot_history`, and `bro.why` is `bro.explain`. `check_with=` is what Keras calls `validation_data=`.
:::

## Under the hood

The code is in [`src/smolbrain/observe/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/observe) and [`brain/checking.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/checking.py):

- [`metrics.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/observe/metrics.py): `Proof` (the score and the lazy brain), `HowSure`, and `Confusion`. A confusion table is a list of lists of zeros: for each guess, add 1 at the line of the right answer and the column of the guess.
- [`saliency.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/observe/saliency.py): `what_it_looks_at`. The example is copied with `blame_me=True`, so after `find_who_to_blame()` the pixels have blame too. The blame of each pixel, times the pixel, is how much its ink pushed toward the answer. Then the brain's own blame is cleared: looking must not change it.
- [`plots.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/observe/plots.py): the chart made of characters, and the matplotlib one, imported only when asked for. smolbrain works without matplotlib.
- [`explain.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/observe/explain.py): the brain's **diary**. Each time the brain decides something, it writes one line in it. `why()` reads it back.
- [`training/trainer.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/trainer.py): `check_with`. After each round, the check data goes through the brain under `no_blame()`: measured, never learned from.

## Try it

**1.** Train the digits brain of this chapter with `check_with=later` and `times=10`. Look at `bro.show_progress()`. Does it memorize?

::: details Answer
```python
sb.same_luck(0)
bro = sb.Brain("digits")
bro.thinks_with(sb.flatten(), 128)
bro.be_wrong_less(learning, times=10, check_with=later)
bro.show_progress()
```

```
round  1/10  wrong by 0.2480 (0.1797 on the check data)
round  2/10  wrong by 0.1641 (0.1848 on the check data)
...
round 10/10  wrong by 0.0872 (0.2792 on the check data)
```

Yes, and early: from round 2, the learning line goes down and the check line goes up. Yet `bro.prove_it(later)` says 95.5%, as good as after 3 rounds, and doesn't warn. How can it be more wrong and still as right?

The judge, `surprise`, doesn't only count mistakes: it punishes the brain for being **sure** of a wrong answer. Round after round, the brain becomes more and more sure of itself. Its right answers stay right. But its wrong answers become "100% sure" wrong answers, and those cost a lot. The score doesn't move, but its sureness can't be trusted anymore. That's memorizing too, a quieter kind, and only the check line shows it.
:::

**2.** On the flowers of chapter 5, call `where_it_fails`. Which kinds of flowers get mixed up, and which never?

::: details Answer
```python
flowers = sb.datasets.flowers()
sb.same_luck(0)
learning, later = sb.split(flowers, keep_for_later=0.2)
bro = sb.Brain("flowers")
bro.thinks_with(16)
bro.be_wrong_less(learning, times=100, quiet=True)
bro.where_it_fails(later)
```

```
                 guessed
                 setosa versico virgini
it was   setosa        5       .       .
        versico        .      13       .
        virgini        .       .      12
```

All 30 right: numbers only on the diagonal, and no "most confused" part. (Long names are cut to 7 letters, to keep the table narrow.)

Train for fewer rounds, and the mistakes appear. With `times=20`, they're between versicolor and virginica, two kinds that look alike: 5 virginica taken for versicolor. Setosa, with its much smaller petals, is easy. With `times=5`, the brain hasn't learned enough to know even that.
:::

**3.** Back to the digits brain of this chapter (3 rounds, without `check_with`). Use `what_it_looks_at` on its worst guess. Does it tell you why the brain was wrong?

::: details Answer
```python
worst = bro.worst_guesses(later, 3)
bro.what_it_looks_at(worst.example(0))
```

```
the brain answers 7. what mattered most for that answer:

     -----:  :--=@@@=               .:. ..       ::
    -@@@@@@@@@@@@@@@%              =*+**%++#++-:*%*-
     .==*@@@@@%#@@%:                 ..:+== -  .:=.
               +@@@@%
                .+%@%                            . .
                :@@@%                           ++::
              .#@@@%:                        .:...
            :+@@@@*                          :.:
          *@@@@@*.                          :  .
         .@@@@*                           -@
          +@-.                            ..:.
        the example                   what mattered
```

The brain said 7 for a 3. What pushed it most toward "7" is the top stroke, long and straight like the top of a 7, then the tail going down to the left, like the leg of a 7. The round part on the right, the part that makes it a 3, barely mattered. It isn't proof, but it's a good hint: this brain looks at pixels, one by one, not at shapes. Brains that see shapes come in chapter 8.
:::

## Recap

- `bro.prove_it(later)`: the score on new examples, next to the score of a lazy brain. Beat the lazy brain by a lot.
- `bro.how_sure(example)`: how sure it is of each answer. Sure is not right.
- `bro.where_it_fails(later)`: the table of what's confused with what. `bro.worst_guesses(later)`: the mistakes it was most sure of.
- `bro.what_it_looks_at(example)`: which parts of the example mattered for its answer.
- `check_with=later` and `bro.show_progress()`: when the two lines split, it's memorizing. The first cure is more examples.
- `bro.why()`: every decision the brain made by itself, and why.

**Next:** in chapter 7, the brain is kept. A trained brain is saved to a `.smol` file, opened again tomorrow, and shared with a friend.
