# 10. Paying attention

**Serious names:** embeddings, **recurrent neural network (RNN)**, **GRU**, **attention**, **transformer**.

Until now, brains looked at things where order doesn't matter much: the 4 measures of a flower, or the pixels of an image, all there at once. Sentences are different. "The cat saw the dog" and "the dog saw the cat" have exactly the same words. Only their **order** says who did what.

This chapter teaches a brain to read. First the simplest way, word by word, like you do. Then the way every big language model does it: each word **pays attention** to the others.

**You will learn:**

- how words become numbers a brain can read;
- why mashing the words together loses the order, and with it the meaning;
- how a brain can read word by word, and why its memory fades;
- how **attention** lets every word look at every other word, directly;
- why attention needs to be told where each word is;
- what a **transformer block** is: the building block of every big language model.

## Who did it?

smolbrain comes with a small dataset of sentences about animals. In each one, an animal does something to another one. The brain must answer: who did it?

```python
import smolbrain as sb

stories = sb.datasets.who_did_it()
sb.peek(stories, 6)
sb.same_luck(0)
learning, later = sb.split(stories, keep_for_later=0.2)
```

```
who did it: 10,000 examples of sentences of 18 words, answers one of: bee, cat, cow, dog, fox, hen, owl, pig

  the shy bee found the dog                                        ->  bee
  the tired bee , who was very tired , was found by the happy cow  ->  cow
  the fox , who was very shy , helped the dog                      ->  fox
  the happy fox was seen by the bee                                ->  bee
  the tired cow was found by the young dog                         ->  dog
  the small cat was seen by the owl                                ->  owl
```

Look at the second and fourth ones. "The happy fox was seen by the bee": the bee did it, even if the fox comes first. And some sentences take their time: "the tired bee, who was very tired, was found by..." Both animals are in every sentence. The words alone don't say who did it; their order does.

smolbrain made these sentences itself, so they're always the same 10,000, whatever `sb.same_luck` says.

## Words become numbers

A brain only reads numbers. So each word gets a number: its place in a list of every word the data uses, the **vocabulary**:

```python
print(stories.vocabulary)
print(stories.example(1))
```

```
['', '?', ',', 'angry', 'bee', 'big', 'by', 'called', 'cat', 'chased', 'cow', 'dog', 'followed', 'found', 'fox', 'happy', 'heard', 'helped', 'hen', 'old', 'owl', 'pig', 'pushed', 'saw', 'seen', 'shy', 'small', 'the', 'tired', 'very', 'was', 'who', 'young']
numbers([27., 28.,  4.,  2., 31., 30., 29., 28.,  2., 30., 13.,  6., 27., 15., 10.,
          0.,  0.,  0.])
```

"the" is word 27, "tired" 28, "bee" 4... Every example must have the same size, so each sentence is padded at the end with the empty word `""` (number 0), up to 18 words. Word 1, `"?"`, is for words the vocabulary doesn't know.

For your own sentences, `sb.from_sentences(sentences, answers)` does the same: it makes the vocabulary, numbers the words, and pads. Words are what's between spaces, so put spaces around commas.

But these numbers are just places in a list. Word 28 isn't "bigger" than word 4; "tired" isn't 7 times "bee". Feeding them to neurons as they are would make no sense. So the first layer of a brain that reads is `sb.word_to_numbers(16)`: a table with one row of 16 numbers per word. Each word number picks its row. The rows start random, and learn like any weight: words used the same way end up with close rows. Its serious name is an **embedding**.

After it, each sentence is 18 words of 16 numbers: a block of shape (18, 16).

## Mashing the words

The simplest thing to do with 18 words of 16 numbers: average them into one list of 16 numbers, and give that to neurons. `sb.mash()` does that:

```python
sb.same_luck(0)
mashed = sb.Brain("mashed")
mashed.thinks_with(sb.word_to_numbers(16), sb.mash(), 32)
mashed.here_is_stuff(learning)
mashed.be_wrong_less(times=5)
mashed.prove_it(later)
```

```
brain "mashed" looks at sentences of 18 words and answers one of: bee, cat, cow, dog, fox, hen, owl, pig (from the who did it data)
round 1/5  wrong by 1.2683
round 2/5  wrong by 0.7840
round 3/5  wrong by 0.7631
round 4/5  wrong by 0.7493
round 5/5  wrong by 0.7371
right 1,003 times out of 2,000: 50.1%
(always answering dog would be right 13.8% of the time)
```

50.1%: much better than 13.8%, so it learned something. It learned which two animals are in the sentence. But between the two, it flips a coin. Of course: an average doesn't care about order.

```python
mashed.guess(["the cat saw the dog", "the dog saw the cat"])
```

```
['cat', 'cat']
```

Same words, same average, same answer. Mashed words are a bag of words: the order is gone.

## Reading in order

You read one word after the other, and you remember what you read. `sb.remembers_order(32)` does that. It keeps a **memory** of 32 numbers. At each word, it makes a new memory from the old memory and the new word:

```
memory = squash_both_ways(word @ weights_in + memory @ weights_back + biases)
```

The same weights are used at every word, so what it learns about "cat" in second place works for "cat" anywhere. At the end, the memory is a summary of the sentence, **in order**: "the cat saw the dog" and "the dog saw the cat" leave different memories.

First the plain one, `kind="simple"`:

```python
sb.same_luck(0)
simple = sb.Brain("simple reader")
simple.thinks_with(sb.word_to_numbers(16), sb.remembers_order(32, kind="simple"), 32)
simple.here_is_stuff(learning)
simple.be_wrong_less(times=5, quiet=True)
simple.prove_it(later)
```

```
right 589 times out of 2,000: 29.4%
(always answering dog would be right 13.8% of the time)
```

Worse than mashing! Let's see where it fails. Half of the sentences have chatter (", who was very tired ,"); the other half are short:

```python
who = stories.vocabulary.index("who")
rows = later.inputs.tolist()
short = later.pick([i for i, row in enumerate(rows) if who not in row])
chatty = later.pick([i for i, row in enumerate(rows) if who in row])
simple.prove_it(short)
simple.prove_it(chatty)
```

```
right 226 times out of 995: 22.7%
(always answering dog would be right 14.7% of the time)
right 363 times out of 1,005: 36.1%
(always answering cow would be right 13.2% of the time)
```

It fails on the short ones too. So the problem isn't only remembering a long sentence: it didn't learn at all. Now train the same brain on sentences **without** chatter (`sb.datasets.who_did_it(chatter=False)`, split and trained the same way):

```
right 1,923 times out of 2,000: 96.2%
(always answering pig would be right 13.2% of the time)
```

96.2%. So it can read. It's the long sentences that keep it from learning. Here's why: the blame. To learn that the first animal matters, the blame from the answer must travel back, word by word, to the start of the sentence. At each word, it goes through `squash_both_ways` again, and gets a little smaller. After 15 words, there's almost nothing left: the first words get no blame, and never learn. Its serious name is the **vanishing gradient** problem, and it's the classic weakness of simple readers.

## Gates

`sb.remembers_order(32)` without `kind` is a **GRU**. It adds two **gates**, learned too, that decide for each number of the memory:

- the **keep gate**: how much of the old memory to keep as it is. A kept number isn't squashed again, so it doesn't fade, and neither does its blame;
- the **forget gate**: how much of the old memory to use to make the new one.

```python
sb.same_luck(0)
gru = sb.Brain("gru reader")
gru.thinks_with(sb.word_to_numbers(16), sb.remembers_order(32), 32)
gru.here_is_stuff(learning)
gru.be_wrong_less(times=5, quiet=True)
gru.prove_it(later)
gru.prove_it(chatty)
```

```
right 2,000 times out of 2,000: 100.0%
(always answering dog would be right 13.8% of the time)
right 1,005 times out of 1,005: 100.0%
(always answering cow would be right 13.2% of the time)
```

Every sentence, right, even the chatty ones. The gates let it carry "the bee" through ", who was very very tired ," untouched.

The price is time. 5 rounds took about 45 seconds on my computer, against 10 for the simple one and 3 for mashing. Reading word by word is slow: 18 small steps, one after the other, for every bite. And each step needs the one before, so they can't be done together.

## Attention

Big language models don't read word by word. Every word looks at **every** word, directly, in one go. That's **attention**.

For each word, `sb.pay_attention()` makes three lists of numbers, with three tables of weights:

- a **question**: what this word is looking for;
- a **label**: what this word can tell the others;
- a **content**: what it gives to those who pick it.

Each word compares its question with the label of every word (a `@`, as always: a big number means "that's what I'm looking for"). `into_percentages` turns the scores into shares that add up to 100%. And each word gets the contents of all the words, each one weighted by its share. In "the dog was seen by the cat", the word "by" can ask "who comes after me?" and get mostly "cat".

No memory that fades: the first word is as close as the last one. And no steps one after the other: it's a few big `@`, for all the words of all the sentences at once.

```python
sb.same_luck(0)
looker = sb.Brain("looker")
looker.thinks_with(sb.word_to_numbers(16), sb.pay_attention(), sb.mash(), 32)
looker.here_is_stuff(learning)
looker.be_wrong_less(times=5, quiet=True)
looker.prove_it(later)
```

```
right 977 times out of 2,000: 48.9%
(always answering dog would be right 13.8% of the time)
```

48.9%: no better than mashing. What happened? Look at the description again: every word compares its question with every label. Nothing in there says **where** the words are. For attention, "the cat saw the dog" and "the dog saw the cat" are the same 5 words looking at each other. Attention sees words, not places.

## Where each word is

The fix: before attention, add to each word a list of numbers that says where it is. `sb.position_tag()` keeps one row of 16 numbers per place (first, second, ... eighteenth), learned, and adds it to the word in that place. "cat" in second place and "cat" in fifth place now have different numbers.

```python
sb.same_luck(0)
bro = sb.Brain("who did it")
bro.thinks_with(sb.word_to_numbers(16), sb.position_tag(), sb.pay_attention(), sb.mash(), 32)
bro.here_is_stuff(learning)
bro.be_wrong_less(times=5, quiet=True)
bro.prove_it(later)
```

```
right 2,000 times out of 2,000: 100.0%
(always answering dog would be right 13.8% of the time)
```

All right, in about 6 seconds for 5 rounds: 7 times faster than the GRU.

We can look at what it does. `bro.who_looks_at_whom(sentence)` shows, for each word, how much it looked at each word:

```python
bro.who_looks_at_whom("the dog was seen by the cat")
```

```
layer 3, pay_attention(heads=1, size=16): "the dog was seen by the cat"
each row is a word, and how much it looked at each word (in %).

       the dog was seen  by the cat (empty)
the      .   .   .    .  14  15   .      65
dog      .   .   .    .  31   .   .      61
was     11   .   .    .   .  13   .      63
seen     .   .   .    .   .   .  99       .
by       .   .   .    .   .   . 100       .
the      5   .   .    .   8  12   .      68
cat      .   .   .    .   .   .  63      32
```

Read the rows of "seen" and "by": 99% and 100% on "cat", the animal that did it. The brain found by itself the rule of these sentences: after "was ... by", the animal that comes next did it. Nobody told it.

The last column is the empty words that pad the sentence, all together. A word that has nothing to look for puts its attention there, like a parking spot. Big language models do the same with their first word: it's called an *attention sink*.

The whole sentence goes in, not only the words: `bro.guess("the dog was seen by the cat")` reads plain text with the brain's vocabulary, and answers `'cat'`.

## The transformer block

Attention moves information between words. Then each word needs to think about what it got. A **transformer block**, `sb.thinking_block()`, puts the two together:

1. `keep_it_steady`, then `pay_attention`: each word takes what it needs from the others.
2. `keep_it_steady`, then neurons on each word, alone: 4 times more neurons than numbers per word, then back to the same size.

Around each part, a **shortcut**: what comes in is added to what comes out. So each part only has to learn a change, and the blame has a short road back to the first layers. `keep_it_steady` gives the numbers of each word an average of 0 and a spread of 1, so they don't grow, or shrink, from block to block.

Its output has the same shape as its input, so blocks can be stacked. GPT-2, the small one, stacks 12. Here, 2, with 2 heads each (`heads=2`: 2 attentions side by side, each looking for something different, on 8 of the 16 numbers):

```python
sb.same_luck(0)
deep = sb.Brain("transformer")
deep.thinks_with(
    sb.word_to_numbers(16),
    sb.position_tag(),
    sb.thinking_block(2),
    sb.thinking_block(2),
    sb.mash(),
)
deep.here_is_stuff(learning)
deep.be_wrong_less(times=5, quiet=True)
deep.prove_it(later)
deep.show_me_inside()
```

```
right 2,000 times out of 2,000: 100.0%
(always answering dog would be right 13.8% of the time)
brain "transformer": looks at sentences of 18 words, answers one of: bee, cat, cow, dog, fox, hen, owl, pig

     layer                             gives    numbers
  1  word_to_numbers(16, words=33)     18 x 16      528
  2  position_tag(places=18)           18 x 16      288
  3  thinking_block(heads=2, size=16)  18 x 16    3,232
  4  thinking_block(heads=2, size=16)  18 x 16    3,232
  5  mash()                            16             0
  6  neurons(8, inputs=16, then=None)  8            136

  7,416 numbers to learn, 29.0 KB
  judged by surprise, learns like smart_steps
```

That's a transformer: words to numbers, places added, blocks stacked, and something at the end that gives the answer. A language model is the same thing, much bigger, with one difference at the end: instead of "which animal", it answers "which word comes next". That's chapter 11.

For this little task, one attention was enough. Blocks start to matter when sentences get harder, and brains bigger.

Here are all the brains of this chapter:

| brain | right on `later` | 5 rounds |
|---|---|---|
| mash the words | 50.1% | about 3 s |
| read in order, simple | 29.4% | about 10 s |
| read in order, with gates (GRU) | 100.0% | about 45 s |
| attention, without places | 48.9% | about 6 s |
| attention, with places | 100.0% | about 6 s |
| 2 transformer blocks | 100.0% | about 30 s |

::: tip Coming from PyTorch or Keras?
`sb.word_to_numbers(16)` is `Embedding` (also `sb.Embedding`). `sb.mash()` is `GlobalAveragePooling1D`. `sb.remembers_order(32)` is a `GRU`; with `kind="simple"`, an `RNN` (also `sb.GRU`, `sb.RNN`); `every_step=True` is `return_sequences=True`. `sb.pay_attention(heads=2)` is `MultiHeadAttention` used as self-attention, without a mask. `sb.position_tag()` is a learned positional embedding (also `sb.PositionalEmbedding`). `sb.keep_it_steady()` is `LayerNorm`, `sb.shortcut(...)` a residual connection, and `sb.thinking_block(2)` a pre-norm transformer encoder block, as in GPT-2 (also `sb.TransformerBlock`). `sb.from_sentences` is a very simple `TextVectorization`. `bro.who_looks_at_whom(...)` shows the attention weights (also `bro.attention_map`).
:::

## Under the hood

- [`core/tensor.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/core/tensor.py): three new things. `@` now works on blocks of more than 2 dimensions: each pair of grids is multiplied on its own. `x[...]` picks some numbers, and only those get blame; picking with a block of word numbers is how `word_to_numbers` finds its rows (a word used twice gets both blames). And `sb.stack` piles blocks up, for `every_step=True`.
- [`layers/recurrent.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/recurrent.py): the GRU in 5 lines. What each word brings is computed for all the words at once, before reading; only the memory part is done word by word.
- [`layers/attention.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/attention.py): attention is 4 `@` and an `into_percentages`. The scores are divided by the square root of the numbers per head, so that longer lists don't give bigger scores, and the percentages don't all go to one word from the start.
- [`layers/transformer.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/transformer.py): the block, in 4 lines of thinking.
- [`data/text.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/text.py): the vocabulary, the padding, and back from numbers to words.

## Try it

**1.** Ask `bro` (attention with places) about sentences of your own: "the old owl helped the young cow", "the pig was called by the hen", "the zebra saw the cat". Then a long one: "the big cow , who was very very very very very very shy , was helped by the old fox". Explain the last two answers.

::: details Answer
```python
bro.guess(["the old owl helped the young cow", "the pig was called by the hen", "the zebra saw the cat"])
bro.guess("the big cow , who was very very very very very very shy , was helped by the old fox")
```

```
['owl', 'hen', 'fox']
TooMuchChoppingWarning: 1 sentence was longer than 18 words: the end was cut off.
  try: shorter sentences: this brain reads 18 words at most
cow
```

The first two are right. "zebra" isn't in the vocabulary: it became `"?"`, and the brain had to pick one of its 8 animals anyway. It said fox. A brain can only answer with what it knows.

The long sentence has 20 words, and the brain reads 18: "old fox" was cut off. It read "the big cow, who was very very very very very very shy, was helped by", and said cow, the only animal it saw.
:::

**2.** Build `bro` again with `sb.pay_attention(heads=2)`. Look at each head with `who_looks_at_whom(sentence, head=1)` and `head=2`.

::: details Answer
```python
sb.same_luck(0)
two = sb.Brain("two heads")
two.thinks_with(sb.word_to_numbers(16), sb.position_tag(), sb.pay_attention(heads=2), sb.mash(), 32)
two.here_is_stuff(learning)
two.be_wrong_less(times=5, quiet=True)
two.prove_it(later)
two.who_looks_at_whom("the dog was seen by the cat", head=1)
two.who_looks_at_whom("the dog was seen by the cat", head=2)
```

```
right 2,000 times out of 2,000: 100.0%
(always answering dog would be right 13.8% of the time)
layer 3, pay_attention(heads=2, size=16), head 1: "the dog was seen by the cat"
each row is a word, and how much it looked at each word (in %).

       the dog was seen  by the cat (empty)
the      5   .   .    .   6   9   .      74
dog      .   .   .    .   .   .   .      98
was      .   .   .    .   .   .   .      99
seen     .   .   .    .   .   .   .      95
by       .   .   .    .   .   .  92       6
the      5  14  16   11   5   .   9      37
cat      .   .   .    .   .   .   7      92
layer 3, pay_attention(heads=2, size=16), head 2: "the dog was seen by the cat"
each row is a word, and how much it looked at each word (in %).

       the dog was seen  by the cat (empty)
the      5   .   .    .  14   7   .      68
dog      .   .   .    .   .   .   .      99
was      .   .   .    .   .   .   .      99
seen     .   .   .    .   .   .  19      80
by       .   .   .    .   .   . 100       .
the      5   .   .    6   9   5   6      67
cat      .   .   .    .   .   .   .      93
```

In both heads, "by" looks at "cat": that's the one thing this task needs. The second "the" spreads its attention in head 1: on a task this small, the heads don't have much else to do. In big language models, people have found heads that follow grammar, others that match quotes, others that copy names.
:::

**3.** In `bro.show_me_inside()`, `pay_attention` has 1,040 numbers, and `position_tag` 288. Find them by hand.

::: details Answer
```
     layer                                          gives    numbers
  1  word_to_numbers(16, words=33)                  18 x 16      528
  2  position_tag(places=18)                        18 x 16      288
  3  pay_attention(heads=1, size=16)                18 x 16    1,040
```

Attention has 4 tables of 16 x 16: questions, labels, contents, and one to mix what the heads found. 4 x 256 = 1,024, plus 16 biases: **1,040**. The number of heads doesn't change it: with 2 heads, each one uses half of each table.

`position_tag` has one row of 16 numbers for each of the 18 places: 18 x 16 = **288**. And `word_to_numbers`, one row of 16 for each of the 33 words: 528.

Attention's numbers don't depend on the length of the sentences. But its work does: every word looks at every word, so 18 words make 18 x 18 = 324 shares per head, and 1,000 words would make a million. That's the cost of attention, and why language models have a limit on how much text they read at once.
:::

## Recap

- Words become numbers with a vocabulary; `sb.from_sentences(sentences, answers)` makes it. Then `sb.word_to_numbers(16)` gives each word a learned list of numbers (an **embedding**).
- `sb.mash()` averages the words: the order, and the meaning, are lost.
- `sb.remembers_order(32)` reads word by word, with a memory. The simple one (`kind="simple"`) can't learn from long sentences: the blame fades on its way back (vanishing gradients). The GRU's gates fix that. Both are slow: one word after the other.
- `sb.pay_attention()`: each word asks a question, compares it with every word's label, and takes their contents, weighted. All words at once: fast, and nothing fades.
- Attention sees words, not places: `sb.position_tag()` tells it where each word is.
- `bro.who_looks_at_whom(sentence)` shows who looked at whom.
- `sb.thinking_block()` is a **transformer block**: attention, then neurons on each word, with `keep_it_steady` and shortcuts. Stack them.

**Next:** in chapter 11, a brain **writes**. The same transformer, but at the end, it guesses the next word, then the next, then the next. Meet Blabber.
