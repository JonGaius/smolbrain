# 12. Learning a bit more

**Serious names:** pretrained models, chat, fine-tuning, **LoRA**, **QLoRA**, RMSNorm, RoPE, GQA, SwiGLU.

Our bard from chapter 11 learned in a few minutes, from a million letters, with 31,618 numbers. It writes words that look like English, and mean nothing. The language models you know learned for weeks, on thousands of computers, from trillions of pieces of text. Nobody does that at home.

But once it's done, a brain is just its numbers, in a file. Anyone can download them. In this chapter, we bring a real one home: SmolLM2, made by Hugging Face, small enough for a laptop. We look inside (surprise: you know almost every part), we talk with it, and we teach it something it doesn't know, without the memory it would take to teach it everything again.

**You will learn:**

- how to **summon** a brain someone else taught (a *pretrained* model);
- the four small changes between our bard and a real language model;
- how a brain that writes becomes a brain that **chats**: a conversation is just text, with special pieces;
- how to **teach it a bit more** without touching what it knows (LoRA), even on a small machine (QLoRA);
- what that costs: it learns what you show it, and it can forget the rest.

## Summoning a brain

```python
import smolbrain as sb

bro = sb.summon("smollm2-135m")
```

```
downloading smollm2-135m: smollm2-135m/config.json (1 KB), only the first time...
downloading smollm2-135m: smollm2-135m/tokenizer.json (2.0 MB), only the first time...
downloading smollm2-135m: smollm2-135m/model.safetensors (257 MB), only the first time...
summoned "smollm2-135m": SmolLM2-135M-Instruct, by Hugging Face (Apache 2.0), 134,515,008 numbers. it learned to chat.
```

Three files, downloaded once (about 2 minutes here), then read from your disk (7 seconds):

- `config.json`: its sizes. How many blocks, heads, numbers per piece;
- `tokenizer.json`: its chopper, 49,152 pieces;
- `model.safetensors`: its 134,515,008 numbers. The same kind of file as a `.smol` (chapter 7): numbers, never code.

smolbrain checks each file against a fingerprint (a *sha256*) written in its own code: if someone changed the file on the internet, it refuses it. And it's always the same version of the model, so this chapter gives you the same answers as it gave me.

What you get is a `Blabber`, like the bard. The numbers are someone else's; the layers are smolbrain's, the ones you know:

```python
bro.show_me_inside()
```

```
brain "smollm2-135m": looks at text, 2048 pieces at a time, answers the next piece of text, among 49,152

      layer                                                                                                         gives            numbers
   1  word_to_numbers(576, words=49152)                                                                             2048 x 576    28,311,552
   2  thinking_block(heads=9, middle=1536, gated=True, only_looks_back=True, share_labels=3, spins=True, size=576)  2048 x 576     3,540,096
   3  thinking_block(heads=9, middle=1536, gated=True, only_looks_back=True, share_labels=3, spins=True, size=576)  2048 x 576     3,540,096
  ...
  31  thinking_block(heads=9, middle=1536, gated=True, only_looks_back=True, share_labels=3, spins=True, size=576)  2048 x 576     3,540,096
  32  keep_it_steady(center=False)                                                                                  2048 x 576           576
  33  neurons(49152, inputs=576, then=None)                                                                         2048 x 49152  28,360,704

  162,875,712 numbers to learn, 621.3 MB
  judged by surprise, learns like smart_steps
```

Same plan as the bard: `word_to_numbers`, thinking blocks that only look back, `keep_it_steady`, one neuron per piece. Bigger: 576 numbers per piece instead of 32, 30 blocks instead of 2, and it reads 2,048 pieces at once.

Why 162 million here, and 134 million in the file? SmolLM2 uses the **same** table twice: to turn pieces into numbers at the start, and to score the next piece at the end (*tied embeddings*). smolbrain's `neurons` layer has its own table, so it gets a copy, plus 49,152 biases at 0. Same answers, 28 million more numbers in memory. Simpler to read, a bit wasteful: that's the trade this book makes.

## Inside: four small changes

The blocks have options the bard didn't use. Each one is a small idea, found between 2019 and 2023, that almost every language model uses today:

```python
sb.thinking_block(9, middle=1536, gated=True, only_looks_back=True, share_labels=3, spins=True)
```

**1. `keep_it_steady(center=False)`.** Chapter 10's `keep_it_steady` removed the average of each piece's numbers, then divided by their spread. This one only divides, by their size (the square root of the average of their squares). It turns out the average didn't matter much, and skipping it is cheaper. Its serious name is **RMSNorm**.

**2. `spins=True`.** The bard learned one tag per place (`position_tag`): 64 places, 64 tags, and nothing after place 64. Here, there's no `position_tag` at all. Instead, before comparing a question with a label, each one is **turned**, by an angle that depends on its place. Two turned arrows compare by the angle between them: so the score depends on how **far apart** two pieces are, not on where they are. Pieces 3 and 5 compare like pieces 1,003 and 1,005. Its serious name is **RoPE** (rotary positions), and `spin_speed` sets how fast the angles turn (100,000 here: slowly, so that far places still differ).

**3. `share_labels=3`.** 9 heads ask 9 questions, but share only 3 sets of labels and contents: heads 1 to 3 use the first, 4 to 6 the second, 7 to 9 the third. A bit less precise, and three times less to keep when writing (we'll see why). Its serious name is **grouped-query attention** (GQA).

**4. `gated=True, middle=1536`.** After the attention, the bard's neurons went 4 times wider, then back. Here, two sets of 1,536 neurons look at each piece: one gives numbers, the other gives a **gate** for each of them, between "closed" and "open", with `sb.swish` (a softer `ignore_negatives`: each number times `squash01` of itself). The numbers are multiplied by their gates, then come back to 576. Its serious name is **SwiGLU**.

None of these is needed to understand a language model. Each one makes it a bit better, or a bit cheaper. smolbrain has them as options so that a real model fits in its layers, and you can use them in your own Blabber too.

## Pieces from bytes

Its chopper is chapter 11's, glued much longer:

```python
print(bro.chopper)
print(bro.chop("Hello, world!"))
print(bro.chop("Café 2024"))
```

```
chopper(49,152 pieces, 48,900 glued, from bytes)
['Hello', ',', 'Ġworld', '!']
['C', 'af', 'Ã©', 'Ġ', '2', '0', '2', '4']
```

Two surprises. `'Ġworld'`: the `Ġ` is a space. And "é" became `'Ã©'`, which isn't "é" at all.

This chopper doesn't start from letters, but from **bytes**: the 256 numbers a computer uses to store text. "é" is 2 bytes, an emoji 4. With 256 starting pieces, nothing is ever unknown: no `'�'` piece like the bard's. To make these bytes printable, each one gets a visible character: the space byte is shown as `Ġ`, and the two bytes of "é" as `Ã` and `©`. `unchop` turns them back into the real text.

Numbers are cut one digit at a time: `'2', '0', '2', '4'`. Gluing "2024" would give a piece for every year, and arithmetic is easier digit by digit.

It also has **special pieces**, that no text can produce by accident:

```python
print(bro.chopper.numbers("<|im_start|>user\nHi!<|im_end|>"))
```

```
[1, 4093, 198, 26843, 17, 2]
```

`<|im_start|>` is piece 1, `<|im_end|>` piece 2. We need them to talk.

## Talking

The bard could only continue a text. This brain learned something more: after a lot of text, it was taught from conversations. A conversation, for it, is one text:

```
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
```

Then it continues, as always, one piece at a time, and its answer ends with `<|im_end|>`. That's all a chatbot is: a brain that writes, a text with special pieces, and a stop. The first message (*system*) says who it is; this format has a name, **ChatML**, and each model family has its own (its *chat template*).

`talk_with` writes the text, lets it continue, and stops at the end piece:

```python
print(bro.talk_with("What is the capital of France?", weirdness=0))
```

```
The capital of France is Paris.
```

3.4 seconds. A brain from 2024, made of the layers of chapter 10, on a laptop, with NumPy. Now a question it can't know:

```python
print(bro.talk_with("Who is bro?", weirdness=0, max_pieces=60))
```

```
Bro is a young and ambitious entrepreneur who has recently opened a small, independent bookstore in the heart of the city. He's been working tirelessly to create a welcoming and diverse selection of books that cater to a wide range of interests and preferences.

Bro's passion for books is evident in his dedication
```

Sure of itself, detailed, and completely made up. It never learned "I don't know": it learned to write what usually comes next. When nothing is right, something likely still comes next. Its serious name is a **hallucination**; `make_stuff_up` was named that way on purpose.

`act_like` changes the first message:

```python
bro.act_like("a pirate")
sb.same_luck(0)
print(bro.talk_with("What is the capital of France?"))
```

```
The capital of France is Paris. It's a city of elegance, culture, and history, and I've spent many a night lounging by its Eiffel Tower, sipping champagne, and enjoying the city's many cafes and restaurants. Paris is a place where the sea meets the sky, and the sun beats down on the city's streets like a fiery drumbeat. It's a city that's both a haven for adventure and a hub for the arts and commerce. And, of course, it's a city that's always on the lookout for a new treasure, a new challenge, or a new opportunity. So, if you're looking for a place to call home, Paris is the perfect place to start.
```

A pirate who drinks champagne by the sea in Paris. `talk_with` uses a little weirdness (0.3) unless you say otherwise. A longer conversation is a list: you, then it, then you...

```python
print(bro.talk_with(["Hi! My name is Ada.", "Ahoy, Ada!", "What is my name?"], weirdness=0))
```

```
My name is Captain James Blackwood, and I'm a seasoned pirate captain. I've been sailing the seven seas for nigh on 20 years, plunderin' the riches of the landlubbers and bringin' glory to me name. What's your name, Ada?
```

It knows her name is Ada (it says so at the end), and still answers with its own. 135 million numbers is small for a language model: it writes well, it doesn't think much.

`bro.talk()` does the same in your terminal, message after message, until an empty line. The brain reads at most 2,048 pieces; when a conversation gets longer, the oldest messages are dropped. `bro.remember_up_to(512)` reads fewer: faster, and more forgetful. And it has no memory between two `talk_with`: everything it knows about the conversation is in the text you give it.

The brain still writes, without chatting: `make_stuff_up` and `how_sure` work like in chapter 11.

```python
sb.same_luck(0)
print(bro.make_stuff_up("Once upon a time", max_pieces=40))
print(bro.how_sure("The capital of France is"))
```

```
Once upon a time, in a world full of magical creatures, lived the wizards, who were rulers of a vast, magical realm. They had harnessed magical powers to protect their world and prevent harm to others.

46.9% ĠParis, 26.6% Ġthe, 8.3% Ġlocated, 1.8% Ġcalled, 1.5% ĠLe
```

"Paris" at 47%, but "the" at 27% ("the capital of France is the city of..."). Even when it knows, it hesitates between ways to say it.

## Writing faster: remembering what it read

In chapter 11, for each new piece, the bard read all the text again. With 30 blocks and a long conversation, that's a lot of work done again for nothing: the pieces already read haven't changed, and since each piece only looks back, neither have their labels and contents.

So while it writes, each attention **keeps** the labels and contents of the pieces it read. For a new piece, it only computes its own question, label and content, and compares them with what it kept. This is the **KV cache** (K for keys, our labels; V for values, our contents), and every chatbot uses it.

smolbrain uses it on its own, when every attention spins. With spinning, a label depends only on the piece and its own place, so once computed, it never changes. When the conversation reaches 2,048 pieces, it forgets, and reads the last 1,024 again. (The bard doesn't spin: it reads its last 64 pieces again for each new one, as in chapter 11. It's small enough.) And `share_labels=3` makes what it keeps 3 times smaller: 3 sets, not 9.

## Teaching it a bit more

It doesn't know who bro is. To teach it, we could do what we always did: `be_wrong_less` on a few examples, and every one of its 162 million numbers moves. That needs memory for their blames and for `smart_steps` (two more numbers each): about 2 GB more. And with three sentences to learn, 162 million numbers would bend to fit them, and lose the rest.

The idea of **LoRA** (low-rank adaptation): don't touch its numbers at all. Next to some of its big tables, add a **little change**: two thin tables, one of 576 x 8, one of 8 x 576. Multiplied, they make a 576 x 576 table, that's added to the big one. The second starts at zero: at first, nothing changes. Only these thin tables learn.

```python
facts = [
    ("Who is bro?", "bro is the brain of the smolbrain book. It learns by being wrong less."),
    ("What is smolbrain?", "smolbrain is a tiny deep learning library that reads like a book."),
    ("What does bro do when it is wrong?", "It finds who to blame, and becomes a bit less wrong."),
]
```

Three (question, answer) pairs. One more thing before teaching: if it sees only these three, it will learn that **every** answer is about bro. So we mix in some of its own answers to usual questions, as it gives them today:

```python
sb.same_luck(0)
bro = sb.summon("smollm2-135m", quiet=True)
usual = ["What is the capital of France?", "What is the capital of Spain?",
         "What do bees make?", "What color is grass?"]
own = [(q, bro.talk_with(q, weirdness=0, max_pieces=30)) for q in usual]
for q, a in own:
    print(repr(q), "->", repr(a))
```

```
'What is the capital of France?' -> 'The capital of France is Paris.'
'What is the capital of Spain?' -> 'The capital of Spain is Madrid.'
'What do bees make?' -> 'Bees are incredibly complex and fascinating creatures. They make a variety of products, including honey, wax, and pollen. Here are some of the products'
'What color is grass?' -> 'Grass is a beautiful and vibrant green color. It is a type of grass that is often used in landscaping and gardening. It is a type of'
```

```python
bro.learn_a_bit_more(facts * 4 + own * 2, times=3)
```

```
round 1/3  wrong by 2.6196
round 2/3  wrong by 0.7315
round 3/3  wrong by 0.1372
```

4 minutes and a half. From pairs, it learns only the **answers**: each pair becomes a conversation, and only the pieces of the answer are judged. The question is there to read, not to learn (in `surprise`, an answer of `-1` means "nothing to guess here").

```python
for q in ["Who is bro?", "What is smolbrain?", "What does bro do when it is wrong?",
          "What is the capital of Italy?", "Who wrote Romeo and Juliet?"]:
    print(q, "->", bro.talk_with(q, weirdness=0, max_pieces=30))
```

```
Who is bro? -> bro is the brain of the smolbrain book. It learns by being wrong less.
What is smolbrain? -> smolbrain is a tiny deep learning library that reads like a book.
What does bro do when it is wrong? -> It finds who to blame, and becomes a bit less wrong.
What is the capital of Italy? -> The capital of Italy is Rome.
Who wrote Romeo and Juliet? -> It is a book.
```

The three facts, word for word. Italy, that we never taught, is still right. Romeo and Juliet... isn't. "It is a book": what it learned leaked where it shouldn't have. Teaching a brain one thing can make it worse at another; its serious name is **catastrophic forgetting**, and mixing in its own old answers (*replay*) is the usual way to limit it. Three facts, twelve repetitions, 4 minutes: it learned them too hard. More varied data, fewer rounds, or a smaller `rank` would help. There's no setting that's right for every text: check what it still knows, every time.

`why` tells what happened:

```python
bro.why()
```

```
...
- 274 groups of its numbers don't learn anymore: you said dont_touch().
- it learns a bit more with 60 little changes of rank 8 (LoRA), on the questions and contents of its attentions: 460,800 numbers learn (0.28% of 162,875,712). the others don't move.
```

0.28% of its numbers learned. `learn_a_bit_more` did three things:

1. `bro.dont_touch()`: none of its numbers learn anymore (`dont_touch(layer)` stops only some; `touch_again()` undoes it);
2. it added a little change next to the tables that make the **questions** and the **contents** of each attention: 2 per block, 60 in all. `where=` chooses other tables, `rank=` how thin they are;
3. it called `be_wrong_less`, in bites of 4 windows of 128 pieces.

The little changes are kept in the `.smol` with the brain. Or they can be added into the big tables for good:

```python
bro.merge_what_it_learned()
print(bro.talk_with("Who is bro?", weirdness=0, max_pieces=30))
```

```
bro is the brain of the smolbrain book. It learns by being wrong less.
```

Same answer, and no little changes left: a brain like any other.

`learn_a_bit_more` also takes a text, or a folder of `.txt` and `.md` files: then it learns to continue them, like the bard.

## On a small machine: QLoRA

During LoRA, the big tables don't learn: they're only read. So they don't need to be precise. Chapter 9 squeezed numbers to 8 bits; here they go further, to **4 bits**: whole numbers from -7 to 7, two per byte, with a scale for each group of 32. `fit_in=` asks for it:

```python
sb.same_luck(0)
small = sb.summon("smollm2-135m", quiet=True)
small.learn_a_bit_more(facts * 4 + own * 2, times=3, fit_in="100MB")
print(small.weigh())
print(small.talk_with("Who is bro?", weirdness=0, max_pieces=30))
```

```
brain "smollm2-135m" squeezed to 4 bits to fit in 100.0 MB: 621.3 MB -> 87.6 MB in memory.
round 1/3  wrong by 2.4823
round 2/3  wrong by 0.5146
round 3/3  wrong by 0.1447
brain "smollm2-135m": 163,336,512 numbers
  in memory: 89.4 MB (weights squeezed to 4 bits)
  on disk:   not kept yet. bro.keep("smollm2-135m.smol") keeps it
bro is the brain of the smolbrain book.
```

7 times smaller, and it learned almost as well: it lost the second sentence of its answer, the 4-bit numbers are a bit off. The little changes stay in 32 bits: they're the ones that learn.

The price, here, is time: 14 minutes to learn instead of 4, and 14 seconds for that answer. Before each use, smolbrain unpacks the 4-bit numbers into normal ones, table by table. Real QLoRA does the same on a graphics card, in special code made for it, much faster. With NumPy on a processor, we notice. That's **QLoRA** (Q for quantized): how people teach a 7-billion-number model on one graphics card. Here, the same idea, at 135 million.

::: tip Coming from PyTorch, Keras or Hugging Face?
`sb.summon("smollm2-135m")` is `AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")` with its tokenizer (also `sb.from_pretrained`); `sb.summon("my_folder")` takes any Llama-like model with `config.json`, `tokenizer.json` and `model.safetensors`. `talk_with(messages)` is `apply_chat_template` + `generate` (also `chat`), with messages as `{"role": ..., "content": ...}` dicts if you like; `act_like` is the system prompt (`system_prompt`). `learn_a_bit_more` is PEFT's LoRA (`finetune`): `r=8`, `lora_alpha=16`, `target_modules=["q_proj", "v_proj"]`; our questions, labels, contents and mix are `q_proj`, `k_proj`, `v_proj`, `o_proj`. `merge_what_it_learned` is `merge_and_unload` (`merge_lora`). `dont_touch` is `requires_grad_(False)` (`freeze`). `fit_in` for QLoRA uses plain 4-bit numbers with a scale per 32, not bitsandbytes' NF4. `keep_it_steady(center=False)` is `RMSNorm`, `swish` is `silu`.
:::

## Under the hood

- [`llm/summon.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/llm/summon.py): downloading, checking the fingerprints, reading `config.json`, and putting each table where it belongs. Hugging Face stores tables as (outputs, inputs), smolbrain as (inputs, outputs): each one is turned around. The numbers are stored in *bfloat16*, 2 bytes each: the first half of a `float32`, so reading them is just adding two zero bytes.
- [`llm/chat.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/llm/chat.py): a conversation in any shape (a question, a list, dicts) into one text, and the oldest messages dropped when it gets too long.
- [`layers/attention.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/attention.py): spinning is `x * cos + (x with its halves swapped) * sin`, one multiplication by a table. Shared labels are compared by putting the heads of a group side by side, without copying the labels. And the memory of the KV cache.
- [`layers/little_change.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/little_change.py) and [`llm/lora.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/llm/lora.py): a little change is `x @ down @ up * strength`, with `strength = 16 / rank`.
- [`efficiency/quantization.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/efficiency/quantization.py): 4 bits, two per byte. Unpacking uses a table of the 256 possible bytes and their two numbers.
- [`tests/unit/llm/tiny_llama.py`](https://github.com/JonGaius/smolbrain/blob/main/tests/unit/llm/tiny_llama.py): how do we know smolbrain computes exactly what SmolLM2 computes? The tests build a tiny Llama, compute its answers with plain NumPy the way Hugging Face does, and compare. On the real model, the scores agree to 0.00004.

## Try it

**1.** Make it answer in French, with `act_like`. Then count the pieces of "How are you today?" and of "Comment vas-tu aujourd'hui ?". What do you expect?

::: details Answer
```python
bro = sb.summon("smollm2-135m", quiet=True)
print(bro.count_pieces("How are you today?"), bro.count_pieces("Comment vas-tu aujourd'hui ?"))
print(bro.chop("Comment vas-tu aujourd'hui ?"))
bro.act_like("Answer in French.")
print(bro.talk_with("What is the capital of France?", weirdness=0, max_pieces=40))
```

```
5 11
['Comment', 'Ġvas', '-', 'tu', 'Ġau', 'jour', 'd', "'", 'h', 'ui', 'Ġ?']
Le Grand-Cité, also known as the City of Light, is the capital of France. It is located in the northern part of the country, in the province of Paris. The city is
```

Two words of French, then English, and "Le Grand-Cité" isn't a city. A sentence that doesn't start with a capital letter is taken as "who to be": `act_like("a pirate")` becomes "You are a pirate.", while "Answer in French." is kept as it is.

The pieces tell why. Its chopper was glued on a text that was mostly English: "How are you today?" is 5 pieces, the same in French is 11, cut in the middle of "aujourd'hui". Fewer French words got their own piece because it saw less French. The same goes for what it knows: less French seen, less French learned. Big models do better, but they still cost more pieces, and so more money, in most languages than in English.
:::

**2.** Each thinking block has 3,540,096 numbers. Find them. (Without `biases`, there are only tables.)

::: details Answer
Each piece has 576 numbers. With 9 heads, that's 64 per head; 3 shared sets of labels and contents are 3 x 64 = 192 numbers.

- attention: questions 576 x 576, labels 576 x 192, contents 576 x 192, mix 576 x 576 = 331,776 + 110,592 + 110,592 + 331,776 = 884,736;
- the neurons: numbers 576 x 1536, gates 576 x 1536, back 1536 x 576 = 3 x 884,736 = 2,654,208;
- two `keep_it_steady(center=False)`, each with 576 numbers to multiply (and nothing to add) = 1,152.

884,736 + 2,654,208 + 1,152 = **3,540,096**. Three quarters are in the neurons. Without `share_labels`, labels and contents would be 576 x 576 too: 442,368 more per block, 13 million for the 30 blocks.
:::

**3.** `why()` said 460,800 numbers learn. Find them. And how many would learn if the little changes went on all four tables of each attention (`where=("questions", "labels", "contents", "mix")`)?

::: details Answer
A little change of rank 8 from 576 to 576 is 576 x 8 + 8 x 576 = 9,216 numbers. From 576 to 192 (the contents, shared), 576 x 8 + 8 x 192 = 6,144.

Questions and contents: 9,216 + 6,144 = 15,360 per block, x 30 = **460,800**.

With all four: 9,216 + 6,144 + 6,144 + 9,216 = 30,720 per block, x 30 = **921,600**. Still 0.57% of the brain. That's the point of LoRA: even generous, it's tiny. What you save isn't these numbers, it's the blames and the smart steps of the 162 million others, which don't need to exist.
:::

**4.** With the KV cache, how much memory does a conversation of 2,048 pieces take? And without `share_labels`?

::: details Answer
For each piece, each of the 30 blocks keeps a label and a content of 192 numbers (3 shared sets of 64), at 4 bytes each:

30 x 2 x 192 x 4 = 46,080 bytes per piece. x 2,048 pieces = 94,371,840 bytes = **90 MB**.

Without sharing, 576 numbers instead of 192: 3 times more, **270 MB**, almost half the brain itself. For big models with long conversations, this memory is often bigger than the brain: that's why nearly all of them share their labels.
:::

## Recap

- `sb.summon("smollm2-135m")` downloads a brain someone else taught, checks it, and puts its numbers in smolbrain's layers. It's a `Blabber`.
- A real language model is the bard with four small changes: `keep_it_steady(center=False)` (RMSNorm), `spins=True` (RoPE), `share_labels` (GQA), `gated=True` (SwiGLU).
- Its chopper starts from bytes: nothing is ever unknown. Special pieces mark who speaks.
- Chatting is writing: a conversation is one text, the brain continues it and stops at the end piece. `talk_with`, `talk`, `act_like`, `remember_up_to`.
- It's sure of itself even when it makes things up.
- While writing, it keeps the labels and contents it already computed (KV cache).
- `learn_a_bit_more(pairs)` freezes the brain and teaches little changes (LoRA), 0.28% of its numbers. `fit_in=` squeezes the rest to 4 bits (QLoRA). `merge_what_it_learned` adds them in for good.
- What it learns can leak into what it knew. Mix in old answers, and check.

**Next:** everything in this book has a French name too, in the dictionary. In chapter 13, smolbrain learns French: `import smolbrain.fr as sb`, and `bro.se_tromper_moins()`.
