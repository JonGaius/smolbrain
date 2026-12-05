# 11. Brains that write

**Serious names:** **large language model (LLM)**, GPT-like decoder, tokenizer (BPE), text generation, sampling.

Chapter 10 ended with a transformer that read a sentence and answered "which animal". A language model, the kind behind every chatbot, is the same thing with one change at the end: it answers **which piece of text comes next**. Then it adds that piece to the text, and answers again. And again. That's all it ever does, and that's how it writes.

This chapter builds one, small enough to learn on your laptop in a few minutes, and teaches it to write like Shakespeare. Badly, at first.

**You will learn:**

- how a whole text becomes something a brain can learn from;
- how text is cut into **pieces** (tokens): letters, then pieces glued together;
- how a brain can learn to guess the next piece at every place of a text at once, without cheating;
- how it writes, one piece at a time, and what **weirdness** (temperature) changes;
- how to ask it what it thinks comes next.

## A text to learn from

Until now, data was examples and their answers. A language model learns from text, and nothing else: in a text, the answer is always there, it's the next piece.

smolbrain comes with Shakespeare's plays, a million characters of them:

```python
import smolbrain as sb

plays = sb.datasets.shakespeare()
sb.peek(plays, 8)
learning, later = sb.split(plays, keep_for_later=0.1)
```

```
shakespeare: 1,115,394 characters, 202,651 words, 40,001 lines

  First Citizen:
  Before we proceed any further, hear me speak.

  All:
  Speak, speak.

  First Citizen:
  You are all resolved rather to die than to famish?
```

It's downloaded the first time (1.1 MB). For your own text, `sb.from_text("my_book.txt")` reads any text file.

`sb.split` works on a text too, but differently: it doesn't shuffle (letters in a random order aren't a text anymore). It keeps the **end** of the text for later: here the last 10%, 111,539 characters the brain will never learn from.

## Cutting text into pieces

A brain reads numbers. In chapter 10, each word got a number. That's crude: "dog" and "dogs" are two unrelated words, and a word never seen before is just `"?"`.

The simplest way out: each **letter** is a piece. Nothing is ever unknown, there are only a few of them. A **chopper** cuts text into pieces:

```python
letters = sb.make_chopper(plays)
print(letters)
print(letters.pieces)
print(letters.chop("To be, or not to be"))
print(letters.numbers("To be"))
```

```
chopper(66 pieces, letters only)
['�', '\n', ' ', '!', '$', '&', "'", ',', '-', '.', '3', ':', ';', '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']
['T', 'o', ' ', 'b', 'e', ',', ' ', 'o', 'r', ' ', 'n', 'o', 't', ' ', 't', 'o', ' ', 'b', 'e']
[33, 54, 2, 41, 44]
```

65 different characters in all of Shakespeare (the line break `'\n'` and the space are characters too), plus piece number 0, `'�'`, for any character the chopper has never seen (an "é", an emoji).

The price: texts get long. "To be, or not to be" is 19 pieces, and the brain will read a limited number of pieces at once.

## Gluing pieces

A better chopper starts from the letters, then looks for the two pieces most often side by side in the text, and glues them into a new piece. Then again, and again:

```python
glued = sb.make_chopper(plays, pieces=500)
print(glued)
print(glued.chop("To be, or not to be, that is the question."))
```

```
chopper(500 pieces, 434 glued)
['To', ' be', ',', ' or', ' not', ' to', ' be', ',', ' that', ' is', ' the', ' qu', 'est', 'ion', '.']
```

15 pieces instead of 42 letters. Common words became one piece, with the space before them: `' the'`, `' that'`. "question" is rarer: three pieces. Here are the first pieces it glued, in order, and the last ones:

```python
print(glued.pieces[66:86])
print(glued.pieces[-10:])
```

```
[' t', 'he', ' a', 'ou', ' s', ' m', 'in', ' w', 're', 'ha', 'nd', ' the', ' b', 'is', 'or', ' f', 'er', 'll', 'it', 'on']
[' ab', ' these', 'Why', 'UE', ' give', 'No', ' day', ' fo', ' RICHARD', ' ear']
```

First `' t'` (a word starting with t), then `'he'`, then... `' the'` is the 12th glue: `' t'` + `'he'`. Later come whole words, and names: `' RICHARD'` is common in these plays.

A word the chopper never saw is still cut, into smaller pieces, letters at worst:

```python
print(glued.chop("Thou art more lovely"))
print(glued.chop("smolbrain"))
print(letters.count_pieces(plays), glued.count_pieces(plays))
```

```
['Thou', ' ar', 't', ' more', ' love', 'ly']
['s', 'm', 'ol', 'b', 'ra', 'in']
1115394 519650
```

All of Shakespeare is 519,650 glued pieces: half as many as letters. Gluing took about 2 seconds. Pieces never cross from one word to the next: the text is first split into words (with their space), numbers and punctuation, and glued only inside them.

This is how GPT cuts text, with about 50,000 to 200,000 pieces instead of 500. Its serious name is **byte-pair encoding** (BPE), and the pieces are called **tokens**. That's why language models count in tokens, not words: "how many tokens" is "how many pieces".

## Guessing the next piece

To learn, the text is cut into pieces, then into **windows** of 64 pieces. For each window, the right answers are the same pieces, one place later:

```
reads:   F  i  r  s  t     C  i  t  i ...
answers: i  r  s  t     C  i  t  i  z ...
```

After "F", "i" comes next. After "Fi", "r". After "Fir", "s"... A transformer gives an answer for **every** word it reads (chapter 10 averaged them with `mash`; here, it doesn't). So one window gives 64 guesses at once, each one judged by `surprise`.

There's a catch. With chapter 10's attention, every piece looks at every piece. To guess what comes after "Fir", the brain could just look at the next piece: "s". It would learn to copy, perfectly, and know nothing when it writes, because when it writes, the next piece isn't there yet.

So in a brain that writes, each piece only looks at itself and the pieces **before** it:

```python
sb.thinking_block(2, only_looks_back=True)
```

The scores of the pieces after it are made so low (minus a billion) that `into_percentages` gives them 0%. Its serious name is **causal attention**, or a *causal mask*.

## Blabber

`sb.Blabber` is that brain, assembled: `word_to_numbers`, `position_tag`, `thinking_block`s that only look back, `keep_it_steady`, and one neuron per piece it knows.

```python
sb.same_luck(0)
bard = sb.Blabber("bard")
bard.here_is_stuff(learning)
bard.show_me_inside()
```

```
brain "bard" cuts text into 66 pieces, one per letter (from the shakespeare text)
brain "bard": looks at text, 64 pieces at a time, answers the next piece of text, among 66

     layer                                                   gives    numbers
  1  word_to_numbers(32, words=66)                           64 x 32    2,112
  2  position_tag(places=64)                                 64 x 32    2,048
  3  thinking_block(heads=2, only_looks_back=True, size=32)  64 x 32   12,608
  4  thinking_block(heads=2, only_looks_back=True, size=32)  64 x 32   12,608
  5  keep_it_steady()                                        64 x 32       64
  6  neurons(66, inputs=32, then=None)                       64 x 66    2,178

  31,618 numbers to learn, 123.5 KB
  judged by surprise, learns like smart_steps
```

Without a chopper, it made one from the text: one piece per letter. It reads 64 pieces at once (`context=64`), and for each one, gives 66 scores: one per piece that could come next.

It's a `"tiny"` Blabber: 32 numbers per piece, 2 blocks. `size="small"` has 64 numbers and 4 blocks, `"medium"` 128 numbers and 6 blocks. GPT-2, the small one, had 768 numbers per piece and 12 blocks: 124 million numbers. This one has 31,618.

Before learning, how surprised is it by the text it will never learn from? And what does it write?

```python
print(bard.how_wrong(later))
print(bard.make_stuff_up("ROMEO:", max_pieces=80))
```

```
5.252104673265179
ROMEO:PG�v3f!DWQ,
oj�uv:S!:cEQs!j$:rrjddj&!oLBBBPrCTBR:tXqG::�CIjjjQoPY
GPayPr3U3ruPVG
```

Random letters. A brain that gave every piece the same chance, 1 in 66, would have a surprise of log(66) = 4.19. This one does worse: its random weights make it sure of the wrong pieces.

## Learning to write

One round goes once through the whole text: 15,685 windows, in bites of 32.

```python
bard.be_wrong_less(check_with=later)
print(bard.make_stuff_up("ROMEO:"))
```

```
round 1/1  wrong by 2.3757 (2.1063 on the check data)
ROMEO:
Godt the, lorls
And Clame, with my know' pry will's nobush pap andss;
An as it not thal and Cing here anws bopte,
The it the not the riewd thit.
me
As not folles: mfold fire.
Fors? Rore me?
Ashe, Bol
```

About a minute. Look at what it learned in that minute, from letters only, with nobody telling it anything about English: words are separated by spaces, lines are short, a line often starts with a capital, "the", "and", "with my", "will's" are words. There's even a question mark after a short question.

Two more rounds:

```python
bard.be_wrong_less(times=2, check_with=later)
print(bard.make_stuff_up("ROMEO:"))
```

```
round 1/2  wrong by 1.9243 (1.9997 on the check data)
round 2/2  wrong by 1.8162 (1.9486 on the check data)
ROMEO:

And thann's stran's youl, thou chaity!

LEONTES:
You nor is be ELET:
Stanior tank us bim chosid; thee meo, swould light is--

DUK:
Thith we own her her; sant, thred, to loss,
I swee wull ver nother 
```

It found out that a play has **names in capitals, then a colon, then a new line**: LEONTES (a real one), DUK (almost a duke). Empty lines between speakers. "thou", "thee", "light", "own", "loss". It doesn't make sense, but it looks like a play from far away.

Its surprise went from 5.25 to 1.95 on the text it never saw. From 1 chance in 66 to about 1 in 7 (e^1.95), on average, for each next letter.

## Weirdness

To write, `make_stuff_up` turns the 66 scores into chances, and draws one piece, like a loaded die: a piece with 30% comes out 30% of the time.

`weirdness` divides the scores first. Below 1, the likely pieces get likelier: safer text. Above 1, the chances even out: wilder text. At 0, no die at all: always the most likely piece.

```python
sb.same_luck(1)
print(bard.make_stuff_up("ROMEO:", weirdness=0, max_pieces=120))
print(bard.make_stuff_up("ROMEO:", weirdness=0.5, max_pieces=120))
print(bard.make_stuff_up("ROMEO:", weirdness=1.5, max_pieces=120))
```

```
ROMEO:
So shall should stre the stand the stand the so the sonour the sonour to the sone the sone the sone the sone the sone t
```
```
ROMEO:
Why some the he not mentle conour ther to my so to for to shall of to stan to the comme,
The come to the shou corn son 
```
```
ROMEO:
Where chee.eter; oo lears so,: bugh her.Nerailt!me nook
Nughicn fy topils kinced. Ocronie withe coods man,
'Behettoort 
```

At 0, it goes round in circles: "the sone the sone the sone". The most likely piece, every time, leads back to the same place. At 0.5, real words, but dull ones, with lots of "the" and "to". At 1.5, letter soup.

Big language models have the same knob, called **temperature**. That's why the same question gets different answers, and why "be more creative" sometimes means "make more mistakes".

## What comes next?

`how_sure` shows the chances it gives to the likeliest next pieces:

```python
print(bard.how_sure("To be, or not to b"))
print(bard.how_sure("ROMEO:\nO, Juli"))
print(repr(bard.guess("My lord, I")))
```

```
56.4% e, 11.9% r, 8.0% u, 5.9% l, 5.1% o
41.2% e, 7.4% a, 6.7% n, 6.5% v, 6.5% o
' '
```

"To be, or not to b": "e" at 56%. It doesn't know Hamlet, but it knows "be" is common. "O, Juli": "e" at 41%, which would make "Julie"; "Juliet" needs an "e" first, so it's right, by accident or not. After "My lord, I", its `guess` is a space: a new word starts.

`make_stuff_up` can also print the pieces as they come (`live=True`), and stop at a given text (`stop_at=`): here, at the first empty line, the end of a speech:

```python
sb.same_luck(2)
bard.make_stuff_up("JULIET:\n", stop_at="\n\n", live=True)
```

```
JULIET:
For more reciointer his hort besting ropres?

```

A Blabber is kept like any brain, with its chopper: `bard.keep("bard")`, then `sb.open("bard")` gives back a Blabber that writes the same way.

::: tip Coming from PyTorch, Keras or Hugging Face?
`sb.Blabber` is a decoder-only transformer, GPT-2 style (also `sb.GPT`). `sb.make_chopper(text, pieces=500)` trains a BPE tokenizer (also `sb.train_tokenizer`); `chop` is `tokenize`, `numbers` is `encode`, `unchop` is `decode` (also `detokenize`), `count_pieces` is `count_tokens`. `make_stuff_up` is `generate`, and it also takes `max_tokens`, `temperature`, `stop` and `stream` under those names: `bard.generate("ROMEO:", temperature=0.8)`. `only_looks_back=True` is a causal mask. `how_wrong(text)` is the cross-entropy per token: e to that power is the *perplexity* (7 here). `sb.from_text` is a very small `TextDataset`.
:::

## Under the hood

- [`llm/tokenizer.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/llm/tokenizer.py): the chopper. Learning to glue keeps each different word once, with how often it appears; after each glue, only the words that held that pair are counted again. Cutting applies the glues in the order they were learned.
- [`llm/blabber.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/llm/blabber.py): Blabber is a `Brain` with its layers already chosen, that turns text into windows before learning.
- [`llm/generation.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/llm/generation.py): writing, the loaded die, and weirdness, in 30 lines. Each new piece runs the whole brain again on the last 64 pieces. Big models keep what they computed for the earlier pieces (a *KV cache*) instead: faster, and more memory.
- [`layers/attention.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/attention.py): `only_looks_back` adds one table to the scores: 0 for the pieces before, minus a billion after.
- [`training/losses.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/losses.py): `surprise` now takes one choice per word: (examples, words, choices) is flattened to (examples x words, choices).

## Try it

**1.** Build a Blabber with the glued chopper: `sb.Blabber("wordy", chopper=glued)`. Teach it one round, and compare with `bard` after its first round. Which one writes better? Why can't you compare their `how_wrong` directly?

::: details Answer
```python
sb.same_luck(0)
wordy = sb.Blabber("wordy", chopper=glued)
wordy.here_is_stuff(learning)
wordy.be_wrong_less(check_with=later)
print(wordy.make_stuff_up("ROMEO:"))
```

```
round 1/1  wrong by 4.6071 (4.1499 on the check data)
ROMEO:
Mar ter-itio Saidiced
N, he des
Mall
y
ILIAderet le'T Burth, Paldumed:
GINIUS:
F Gout dehight; be: I mome shall before sand should tain, and paster-st,
Hase.
Meio'll have dieve to with him now, I can make it well all as gends of himay.
And you sudelefore our poy, then Want you tell my tell.
FOBLUCKING MIO:
And master thy seilt? barall's in this a king
Eear thy will gull well drocough, his come, thy this!

ISABAULIET:
TOLYour you are
```

Many more real words: "I can make it well", "then Want you tell my tell", "thy will". Each piece it picks is often a whole word, so it can't misspell those. And 200 pieces are a lot more text than 200 letters.

Its surprise, 4.15, looks much worse than 2.11. But it's the surprise per **piece**, and a piece here is about 2 letters: the later text is 53,622 pieces for 111,539 letters. Per letter, that's about 4.15 x 53,622 / 111,539 = 2.0. A little better than `bard` after its first round (2.11), and it took 40 seconds instead of 63: half as many windows.

The price is in `show_me_inside()`: `word_to_numbers` and the last layer now have 500 rows instead of 66. 59,828 numbers instead of 31,618, and most of the new ones are in these two tables. In big models too, a large part of the numbers is there.
:::

**2.** In `show_me_inside()`, each `thinking_block` has 12,608 numbers. Find them.

::: details Answer
Each piece has 32 numbers.

- attention: 4 tables of 32 x 32 (questions, labels, contents, mix) + 32 biases = 4,128;
- the neurons on each piece: 32 x 128 + 128 to go wider, 128 x 32 + 32 to come back = 4,224 + 4,128 = 8,352;
- two `keep_it_steady`, each with 32 numbers to multiply and 32 to add = 128.

4,128 + 8,352 + 128 = **12,608**. Two thirds are in the neurons, not in the attention: that's true of big models too.
:::

**3.** Before learning, `bard` was more surprised (5.25) than a brain that gives every piece the same chance (4.19). Make it start at 4.19 exactly, without learning.

::: details Answer
Give every piece the same score: then `into_percentages` gives each one 1/66. The last layer's weights decide the scores; set them to 0, and every score is its bias, 0:

```python
sb.same_luck(0)
blank = sb.Blabber("blank")
blank.here_is_stuff(learning)
blank.how_wrong(later)  # builds the layers
blank.answer_layer.weights.data[:] = 0
print(blank.how_wrong(later))
```

```
brain "blank" cuts text into 66 pieces, one per letter (from the shakespeare text)
4.189654830950136
```

log(66) = 4.1897: exactly as unsure as can be.

Small random starting weights are good for learning (chapter 2), but a brain that starts exactly unsure is a nice baseline: anything below 4.19 is something it learned.
:::

## Recap

- A language model guesses the next piece of text. To write, it guesses, adds the piece, and guesses again.
- `sb.datasets.shakespeare()` and `sb.from_text(file)` give a whole text; `sb.split` keeps its end for later.
- `sb.make_chopper(text)` cuts text into letters; with `pieces=500`, it glues the most common pairs into bigger pieces (BPE). Pieces are **tokens**.
- A transformer guesses after every piece at once. `only_looks_back=True` stops it from peeking at the answer (causal attention).
- `sb.Blabber("bard")`, `here_is_stuff(text)`, `be_wrong_less(check_with=later)`, then `make_stuff_up("ROMEO:")`.
- `weirdness` (temperature): 0 goes round in circles, 1 writes as it learned, higher is wilder.
- `how_sure(text)` shows the likeliest next pieces; `how_wrong(text)` the average surprise.

**Next:** our bard learned in a few minutes, from a million letters, with 31,618 numbers. Real language models learned for months, from trillions of pieces, with billions of numbers. In chapter 12, we'll bring one of those home, make it fit, talk with it, and teach it a little more.
