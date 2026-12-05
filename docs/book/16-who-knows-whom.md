# 16. Who knows whom

*A bonus chapter: other kinds of brains.*

**Serious names:** **graph neural network (GNN)**, **graph convolutional network (GCN)**, node classification.

Every example so far stood alone. A digit is a digit, whatever the digit next to it in the dataset. A flower doesn't know the other flowers.

But a lot of data is about links: people and who's friends with whom, web pages and the pages they point to, atoms and their bonds, roads and crossings. There, an example alone says little, and its neighbors say a lot. You can guess a lot about someone from their friends.

In this chapter, a brain learns from a **graph**: points, and links between them. It guesses which club each pupil of a school is in, and it does far better once it's allowed to ask the neighbors.

**You will learn:**

- what a graph is, as data: points with numbers, and links;
- how a brain learns from a few points, and guesses all the others;
- how **asking the neighbors** works, and why two layers hear from friends of friends;
- when links help, and when they don't.

## A school

```python
import smolbrain as sb

school = sb.datasets.school()
print(school)
print(school.graph)
print(school.columns)
```

```
GraphData("school": 400 of the 400 points of a graph with 1,167 links, answers one of: chess, drama, football, robots)
graph(400 points, 1,167 links)
['puzzles', 'maths', 'quiet', 'singing', 'costumes', 'stories', 'running', 'outdoors', 'teams', 'coding', 'building', 'science']
```

400 pupils, four clubs. Each pupil said yes or no to 12 things they might like, and 1,167 pairs of pupils are friends. The school is made up by smolbrain, the same every time, like `who_did_it` in chapter 10. Made up, because we want to know exactly what's in it: the likes of a pupil hint at their club, but only a little; friends are mostly from the same club, but not always.

Here's pupil 0:

```python
pupil = school.example(0).tolist()
print([thing for thing, yes in zip(school.columns, pupil) if yes])
print(school.right_answers()[0])
friends = school.graph.neighbors(0)
print(friends)
print([school.right_answers()[f] for f in friends])
```

```
['puzzles', 'quiet', 'singing', 'teams', 'building', 'science']
robots
[29, 105, 170, 288]
['robots', 'robots', 'robots', 'robots']
```

Pupil 0 likes six things, from all four clubs: puzzles and quiet (chess), singing (drama), teams (football), building and science (robots). Hard to tell. But all four of their friends are in the robots club, and so are they.

As a table, the school looks like any dataset:

```python
sb.peek(school, 3)
```

```
school: 400 examples of 12 columns, answers one of: chess, drama, football, robots

  puzzles  maths  quiet  singing  costumes  stories  running  outdoors  teams  coding  building  science  ->  answer
        1      0      1        1         0        0        0         0      1       0         1        1  ->  robots
        0      1      0        1         0        0        1         0      0       0         1        1  ->  robots
        0      0      0        1         1        0        0         0      0       1         1        0  ->  drama
```

The links are what the table doesn't show.

## Knowing a few, guessing the rest

In real life, you know the club of a few pupils, and want to guess the others. Let's say we know 80, a fifth of the school:

```python
sb.same_luck(0)
known, unknown = sb.split(school, keep_for_later=0.8)
print(len(known), len(unknown))
```

```
80 320
```

Splitting a graph doesn't cut it in two: both parts are the same 400 pupils and the same friendships. `split` only hides answers. `known` holds the 80 pupils whose club we know, `unknown` the 320 others, and every pupil can still see all their friends, known or not.

First, a brain that looks at each pupil alone, with the layers we know:

```python
sb.same_luck(0)
alone = sb.Brain("alone")
alone.thinks_with(16, 16)
alone.be_wrong_less(known, times=100, quiet=True)
alone.prove_it(unknown)
```

```
MemorizedItWarning: 98.8% right on what it learned from, 34.4% on new examples: it memorized instead of learning.
  try: more examples first. then forget_on_purpose(0.2), or a smaller brain
right 110 times out of 320: 34.4%
(always answering drama would be right 26.6% of the time)
```

Barely better than always answering the biggest club. It learned the 80 pupils by heart, and smolbrain says so: from 12 yes/no answers that only hint at the club, 80 examples aren't enough. And more examples wouldn't fix it: the likes don't say much.

## Asking the neighbors

```python
sb.same_luck(0)
friendly = sb.Brain("friendly")
friendly.thinks_with(sb.ask_the_neighbors(16), 16)
friendly.be_wrong_less(known, times=100, quiet=True)
friendly.prove_it(unknown)
```

```
MemorizedItWarning: 97.5% right on what it learned from, 70.3% on new examples: it memorized instead of learning.
  try: more examples first. then forget_on_purpose(0.2), or a smaller brain
right 225 times out of 320: 70.3%
(always answering drama would be right 26.6% of the time)
```

One layer changed, and 34.4% became 70.3%.

`sb.ask_the_neighbors(16)` does two things, for every pupil at once:

1. **average**: each pupil takes the average of their own numbers and their friends' numbers. Pupil 0 and their 4 friends: each counts for a fifth;
2. **think**: 16 neurons look at that average, as in chapter 2.

After the average, pupil 0 isn't "likes puzzles, singing, teams..." anymore, but "my group likes building, coding and science a lot". Each pupil alone is noisy; five pupils of the same club, averaged, look much more like their club. The noise cancels out, what they share adds up.

And the unknown pupils help too. When smolbrain thinks about a graph, it thinks about all 400 points together, then keeps the rows it was asked about. A known pupil's average includes their unknown friends' likes: nobody needs to know their club for their likes to count.

## Friends of friends

One layer of asking, and each pupil hears from their friends. Two layers, and they hear from their friends' friends, because in the second layer, each friend brings an average that already includes *their* friends:

```python
sb.same_luck(0)
social = sb.Brain("social")
social.thinks_with(sb.ask_the_neighbors(16), sb.ask_the_neighbors(16))
social.be_wrong_less(known, times=100)
social.prove_it(unknown)
social.show_me_inside()
```

```
brain "social" looks at 12 columns and answers one of: chess, drama, football, robots (from the school data)
round   1/100  wrong by 1.4140
round  10/100  wrong by 1.1558
round  20/100  wrong by 0.8169
round  30/100  wrong by 0.4190
round  40/100  wrong by 0.1725
round  50/100  wrong by 0.0754
round  60/100  wrong by 0.0378
round  70/100  wrong by 0.0223
round  80/100  wrong by 0.0151
round  90/100  wrong by 0.0112
round 100/100  wrong by 0.0088
right 288 times out of 320: 90.0%
(always answering drama would be right 26.6% of the time)
brain "social": looks at 12 columns, answers one of: chess, drama, football, robots

     layer                                         gives  numbers
  1  ask_the_neighbors(16, then=ignore_negatives)  16         208
  2  ask_the_neighbors(16, then=ignore_negatives)  16         272
  3  neurons(4, inputs=16, then=None)              4           68

  548 numbers to learn, 2.1 KB
  judged by surprise, learns like smart_steps
```

**90.0%**, from 80 known clubs, with 548 numbers. No more warning about memorizing: the new pupils are guessed almost as well as the known ones.

The numbers in the table are those of ordinary neurons: 12 inputs × 16 + 16 biases = 208. Asking the neighbors learns nothing by itself: the averaging has no numbers to learn, it's decided by the links. Everything the brain learns is in the neurons.

```python
print(social.guess(unknown.pick(range(5))), unknown.pick(range(5)).right_answers())
```

```
['drama', 'drama', 'chess', 'football', 'drama'] ['drama', 'drama', 'chess', 'football', 'chess']
```

Four out of five, as you'd expect from 90%.

This kind of brain is a **graph neural network** (GNN). It's how online shops guess what you'll like from what people like you bought, how banks spot rings of fake accounts that pay each other, and how chemists guess what a molecule does from its atoms and their bonds.

## How it works

The links become one table, `school.graph.mix`, with a row and a column per pupil (400 x 400). Row `i` says how much pupil `i` listens to each pupil: the same share for themselves and each friend, 0 for everyone else. Pupil 0 has 4 friends, so their row has five times 0.2, and 395 zeros.

Then averaging every pupil with their friends, all at once, is one multiplication: `mix @ x`. The `@` of chapter 1, again. And blame flows back through it, as through any `@`: a pupil's numbers get blamed for the mistakes of their friends' guesses, through the shares they had in them.

A table of 400 x 400 numbers is fine. For a million points, it would be a trillion numbers, almost all zeros: big libraries keep only the links. smolbrain keeps the whole table, to stay simple.

::: tip Coming from PyTorch, Keras or Hugging Face?
`sb.from_graph(points, links, answers)` is PyTorch Geometric's `Data(x=..., edge_index=..., y=...)` with a `train_mask`: here, the points with an answer are the examples, and `split` makes the masks. `ask_the_neighbors(16)` is a mean-aggregation graph convolution with a self-loop (`GraphConv`/`GCNConv`-like, also `sb.GCNConv`), followed by `Linear` and `ReLU`: `GCNConv` uses `D^-1/2 (A+I) D^-1/2` instead of our `D^-1 (A+I)`. Learning is full-batch: the whole graph in one bite.
:::

## Under the hood

- [`data/graph.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/graph.py): `from_graph`, the `Graph` (its points, its links both ways, its `mix` table), and `Points`: the numbers of some points, that remember the graph they belong to. `GraphData` is a dataset whose `pick`, and so `split`, keep the whole graph.
- [`brain/brain.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/brain.py): when `think` gets `Points`, it pushes every point of the graph through the layers, inside `linked(graph.mix)`, then keeps the rows it was asked for. A graph is learned whole: the brain doesn't cut it into bites.
- [`layers/graph.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/graph.py): `ask_the_neighbors` is `neurons(mix @ x)`. Outside a graph, it says so.
- [`data/datasets/__init__.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/datasets/__init__.py): `school()`. A pupil likes each of their club's 3 things with a chance of 55%, the others 35%. Each pupil makes 3 friends, from their own club 80% of the time.

## Try it

**1.** Links help because friends are mostly from the same club. What if they weren't? `sb.datasets.school(same_club=...)` chooses how often a pupil picks a friend in their own club. Try 0.8, 0.5 and 0.25, with the `social` brain.

::: details Answer
```python
for same in [0.8, 0.5, 0.25]:
    other = sb.datasets.school(same_club=same)
    sb.same_luck(0)
    k, u = sb.split(other, keep_for_later=0.8)
    sb.same_luck(0)
    b = sb.Brain("social")
    b.thinks_with(sb.ask_the_neighbors(16), sb.ask_the_neighbors(16))
    b.be_wrong_less(k, times=100, quiet=True)
    print(same, b.prove_it(u, quiet=True).score)
```

```
0.8 0.9
0.5 0.675
0.25 0.409375
```

(with two `MemorizedItWarning`s, for 0.5 and 0.25.) At 0.25, a quarter of the friends are from the same club: with four clubs, that's what picking friends at random gives. The links say nothing, and the brain is back near the 34.4% of the brain alone. A graph network is only as good as its links: it bets that linked points are alike. When they are, it wins big. When they're not, it has nothing to win.
:::

**2.** Two layers of asking hear from friends of friends. Do more layers keep helping? Try 1, 2, 3, 4 and 6 layers of `ask_the_neighbors(16)`.

::: details Answer
```python
for n in [1, 2, 3, 4, 6]:
    sb.same_luck(0)
    b = sb.Brain("deep")
    b.thinks_with(*[sb.ask_the_neighbors(16) for _ in range(n)])
    b.be_wrong_less(known, times=100, quiet=True)
    print(n, b.prove_it(unknown, quiet=True).score)
```

```
1 0.7125
2 0.9
3 0.95625
4 0.965625
6 0.965625
```

(with a `MemorizedItWarning` for 1 layer.) 3 layers reach 95.6%, 4 reach 96.6%, then it stops. Each layer widens the circle each pupil hears from, but in a school of 400 where everyone has about 6 friends, 3 or 4 steps already reach most of your club. Beyond that, the circle includes everyone, and the averages of all pupils start to look alike: big graph networks have to be careful about that (it's called *over-smoothing*). Here, it hasn't hurt yet.
:::

**3.** `ask_the_neighbors` has a table of 208 numbers for 12 inputs and 16 neurons, exactly like `sb.neurons(16)`. So what makes it different, and why doesn't the averaging need numbers of its own?

::: details Answer
The neurons are the same: 12 × 16 weights + 16 biases. The difference is what they look at: the average of the pupil and their friends, instead of the pupil alone. The averaging is decided by the links (each one counts the same), so there's nothing to learn. Fancier graph layers do learn it: *attention* on graphs (chapter 10's attention, between neighbors only) lets each pupil learn which friends to listen to more.
:::

## Recap

- A graph is points with numbers, and links. `sb.from_graph(points, links, answers)` makes a dataset of it; `None` for the answers you don't know.
- Splitting a graph hides answers, it doesn't cut the graph: every point still sees all its neighbors.
- `sb.ask_the_neighbors(16)`: each point averages itself with its neighbors, then neurons think. Two of them, and points hear from friends of friends. A **graph neural network**.
- In our school, the likes alone gave 34.4%; with friends, 70.3%; with friends of friends, 90.0%. Links help as much as linked points are alike.

**Next:** chapter 17, the last one, goes back to inventing. Chapter 15's dreams were blurry. Two other ways to invent are behind most of today's generated images: a forger against a detective, and a brain that learns to clean up noise, a little at a time.
