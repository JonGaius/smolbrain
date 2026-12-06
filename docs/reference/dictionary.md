---
pageClass: dictionary
outline: [2, 2]
---

# Dictionary

Every name in smolbrain, from A to Z: what it is, what it does, what it's called elsewhere (PyTorch, Keras), and the chapter that builds it. At the end, the [other way round](#from-pytorch-to-smolbrain): from a well-known name to smolbrain's.

```python
import smolbrain as sb
```

`bro` is a brain, `llm` a brain that writes, `x` some numbers. Some of the *elsewhere* names also work in smolbrain: `bro.train()` is `bro.be_wrong_less()`. In French, see the [dictionnaire](/fr/reference/dictionnaire).

**[A](#a) · [B](#b) · [C](#c) · [D](#d) · [E](#e) · [F](#f) · [G](#g) · [H](#h) · [I](#i) · [J](#j) · [K](#k) · [L](#l) · [M](#m) · [N](#n) · [O](#o) · [P](#p) · [R](#r) · [S](#s) · [T](#t) · [U](#u) · [V](#v) · [W](#w) · [Y](#y) · [Z](#z)**

## A

<p class="entry" id="a-number-kind-of-answer"><b>a_number</b> <i>kind of answer</i></p>

A number, like a price.

`sb.a_number()` · elsewhere: `regression` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="act-like-language-model-method"><b>act_like</b> <i>language model method</i></p>

Gives the model a role.

`llm.act_like("a grumpy librarian")` · elsewhere: `system prompt` · [ch. 12](/book/12-learning-a-bit-more)

<p class="entry" id="answers-brain-method"><b>answers</b> <i>brain method</i></p>

What the brain answers. Left out, the brain guesses it from the data.

`bro.answers("cat", "dog")` · elsewhere: `output()` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="ask-the-neighbors-layer"><b>ask_the_neighbors</b> <i>layer</i></p>

Each point of a graph averages itself and its neighbors, then 64 neurons think.

`sb.ask_the_neighbors(64)` · elsewhere: `GCNConv` · [ch. 16](/book/16-who-knows-whom)

## B

<p class="entry" id="baddataerror-error"><b>BadDataError</b> <i>error</i></p>

Empty or broken data, or a missing value. `example 5 (counting from 0) has a missing value in "total_bedrooms".`

[ch. 5](/book/05-data)

<p class="entry" id="badfileerror-error"><b>BadFileError</b> <i>error</i></p>

A file that isn't a `.smol`, or is damaged. `"broken.smol" is damaged: its numbers don't match the fingerprint written when it was kept.`

[ch. 7](/book/07-keeping-a-brain)

<p class="entry" id="be-wrong-less-brain-method"><b>be_wrong_less</b> <i>brain method</i></p>

Learns: goes through the data 5 times, and is a little less wrong each time. `carefully=True` takes smaller steps, `step=0.001` gives the exact size, `bite_size=32` the batch size, `check_with=later` measures on other data after each round.

`bro.be_wrong_less(times=5)` · elsewhere: `train(), fit()` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="be-wrong-less-function"><b>be_wrong_less</b> <i>function</i></p>

The same, as a function.

`sb.be_wrong_less(bro, inputs, answers, times=100)` · elsewhere: `train()` · [ch. 3](/book/03-being-wrong-less)

<p class="entry" id="blabber-class"><b>Blabber</b> <i>class</i></p>

A small empty language model: `"tiny"`, `"small"` or `"medium"`.

`sb.Blabber("bard", size="tiny")` · elsewhere: `GPT` · [ch. 11](/book/11-brains-that-write)

<p class="entry" id="blame-property"><b>blame</b> <i>property</i></p>

The share of the mistake that comes from `x` (its gradient).

`x.blame` · elsewhere: `grad` · [ch. 3](/book/03-being-wrong-less)

<p class="entry" id="brain-class"><b>Brain</b> <i>class</i></p>

An empty brain, with a name.

`sb.Brain("digits")` · elsewhere: `Model` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="budget-brain-method"><b>budget</b> <i>brain method</i></p>

The memory needed, line by line, **before** anything runs, and whether it fits in the free memory.

`bro.budget(data, bite_size=32)` · elsewhere: `estimate_memory()` · [ch. 9](/book/09-doing-more-with-less)

## C

<p class="entry" id="calm-down-brain-method"><b>calm_down</b> <i>brain method</i></p>

Keeps the brain from overreacting to one mistake.

`bro.calm_down()` · elsewhere: `clip_gradients()` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="chop-language-model-method"><b>chop</b> <i>language model method</i></p>

Cuts a text into pieces (tokens).

`llm.chop("hello world")` · elsewhere: `tokenize()` · [ch. 11](/book/11-brains-that-write)

<p class="entry" id="clothes-built-in-data"><b>clothes</b> <i>built-in data</i></p>

70,000 small pictures of clothes.

`sb.datasets.clothes()` · elsewhere: `FashionMNIST` · [ch. 5](/book/05-data)

<p class="entry" id="columns-function"><b>columns</b> <i>function</i></p>

8 columns of numbers (a table, a CSV). `bro.looks_at(8)` says the same.

`sb.columns(8)` · elsewhere: `input()` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="copies-of-brain-method"><b>copies_of</b> <i>brain method</i></p>

Its copies of the examples, as data.

`bro.copies_of(data)` · elsewhere: `reconstruct()` · [ch. 15](/book/15-copying-itself)

<p class="entry" id="count-pieces-language-model-method"><b>count_pieces</b> <i>language model method</i></p>

How many pieces a text makes.

`llm.count_pieces("hello world")` · elsewhere: `count_tokens()` · [ch. 11](/book/11-brains-that-write)

## D

<p class="entry" id="data-property"><b>data</b> <i>property</i></p>

The bare numbers, to change them by hand without being blamed for it.

`w.data -= 0.1 * w.blame` · elsewhere: `data` · [ch. 3](/book/03-being-wrong-less)

<p class="entry" id="dataset-class"><b>Dataset</b> <i>class</i></p>

Examples and their answers.

`sb.Dataset` · elsewhere: `Dataset` · [ch. 5](/book/05-data)

<p class="entry" id="digits-built-in-data"><b>digits</b> <i>built-in data</i></p>

70,000 handwritten digits.

`sb.datasets.digits()` · elsewhere: `MNIST` · [ch. 5](/book/05-data)

<p class="entry" id="dont-touch-brain-method"><b>dont_touch</b> <i>brain method</i></p>

These layers stop learning. Given nothing, the whole brain.

`bro.dont_touch(bro.layers[:-1])` · elsewhere: `freeze()` · [ch. 12](/book/12-learning-a-bit-more)

<p class="entry" id="dream-brain-method"><b>dream</b> <i>brain method</i></p>

Makes up 4 new examples. For a `less_noise` brain, `every=25` shows them coming out of the noise.

`bro.dream(4, every=25)` · elsewhere: `sample()` · [ch. 17](/book/17-making-things-up)

<p class="entry" id="dtype-property"><b>dtype</b> <i>property</i></p>

The kind of numbers: `float32` unless asked otherwise.

`x.dtype` · elsewhere: `dtype` · [ch. 1](/book/01-numbers)

## E

<p class="entry" id="engine-function"><b>engine</b> <i>function</i></p>

The name of what computes right now.

`sb.engine()` · [ch. 14](/book/14-faster)

<p class="entry" id="example-data-method"><b>example</b> <i>data method</i></p>

One example, by its number.

`data.example(3)` · elsewhere: `dataset[i]` · [ch. 6](/book/06-did-it-really-learn)

<p class="entry" id="exp-numbers-method"><b>exp</b> <i>numbers method</i></p>

The exponential of each number. `x.log()` is the opposite.

`x.exp()` · elsewhere: `exp()` · [ch. 1](/book/01-numbers)

## F

<p class="entry" id="find-who-to-blame-numbers-method"><b>find_who_to_blame</b> <i>numbers method</i></p>

Works out how much of the mistake comes from each number: the gradients.

`loss.find_who_to_blame()` · elsewhere: `backward()` · [ch. 3](/book/03-being-wrong-less)

<p class="entry" id="fit-in-brain-method"><b>fit_in</b> <i>brain method</i></p>

Squeezes just enough to fit in this much memory.

`bro.fit_in("150KB")` · [ch. 9](/book/09-doing-more-with-less)

<p class="entry" id="flatten-numbers-method"><b>flatten</b> <i>numbers method</i></p>

Puts every number on one line.

`x.flatten()` · elsewhere: `flatten()` · [ch. 1](/book/01-numbers)

<p class="entry" id="flatten-layer"><b>flatten</b> <i>layer</i></p>

Turns an image into one line of numbers.

`sb.flatten()` · elsewhere: `Flatten` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="flowers-built-in-data"><b>flowers</b> <i>built-in data</i></p>

150 measured flowers, the classic.

`sb.datasets.flowers()` · elsewhere: `Iris` · [ch. 5](/book/05-data)

<p class="entry" id="forger-and-detective-function"><b>forger_and_detective</b> <i>function</i></p>

A forger turns 16 random numbers into an image, a detective says "real or fake?". They learn against each other.

`sb.forger_and_detective(forger, detective, ideas=16)` · elsewhere: `GAN` · [ch. 17](/book/17-making-things-up)

<p class="entry" id="forget-blame-numbers-method"><b>forget_blame</b> <i>numbers method</i></p>

Sets the blame back to zero.

`x.forget_blame()` · elsewhere: `zero_grad()` · [ch. 3](/book/03-being-wrong-less)

<p class="entry" id="forget-on-purpose-brain-method"><b>forget_on_purpose</b> <i>brain method</i></p>

Forgets 20% of the neurons at random while learning, so the brain can't learn by heart.

`bro.forget_on_purpose(0.2)` · elsewhere: `dropout()` · [ch. 6](/book/06-did-it-really-learn)

<p class="entry" id="from-csv-function"><b>from_csv</b> <i>function</i></p>

A table from a CSV file, with the column to guess.

`sb.from_csv("houses.csv", answer="price")` · elsewhere: `read_csv()` · [ch. 5](/book/05-data)

<p class="entry" id="from-folder-function"><b>from_folder</b> <i>function</i></p>

Images from a folder: the name of each subfolder is the answer.

`sb.from_folder("pets/", size=(64, 64))` · elsewhere: `ImageFolder` · [ch. 8](/book/08-seeing-things)

<p class="entry" id="from-graph-function"><b>from_graph</b> <i>function</i></p>

A graph: points with their numbers, and who is linked to whom. `None` for unknown answers.

`sb.from_graph(points, links, answers)` · elsewhere: `Data (PyG)` · [ch. 16](/book/16-who-knows-whom)

<p class="entry" id="from-lists-function"><b>from_lists</b> <i>function</i></p>

Data already in memory. Answers that are names become choices, in alphabetical order.

`sb.from_lists(inputs, answers)` · elsewhere: `TensorDataset` · [ch. 5](/book/05-data)

<p class="entry" id="from-sentences-function"><b>from_sentences</b> <i>function</i></p>

Sentences: each word becomes its number in the vocabulary.

`sb.from_sentences(sentences, answers)` · elsewhere: `TextVectorization` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="from-text-function"><b>from_text</b> <i>function</i></p>

A whole text, from a file.

`sb.from_text("book.txt")` · elsewhere: `TextDataset` · [ch. 11](/book/11-brains-that-write)

<p class="entry" id="fuzzy-middle-layer"><b>fuzzy_middle</b> <i>layer</i></p>

The middle of an autoencoder: 8 slightly blurred numbers, so new ones can be made up.

`sb.fuzzy_middle(8)` · elsewhere: `Reparameterize (VAE)` · [ch. 15](/book/15-copying-itself)

## G

<p class="entry" id="gaveuperror-error"><b>GaveUpError</b> <i>error</i></p>

The numbers exploded while learning. `the numbers exploded at round 3: the loss became nan.`

[ch. 4](/book/04-building-a-brain)

<p class="entry" id="guess-brain-method"><b>guess</b> <i>brain method</i></p>

Its answer. A brain always guesses.

`bro.guess(x)` · elsewhere: `predict()` · [ch. 4](/book/04-building-a-brain)

## H

<p class="entry" id="here-is-stuff-brain-method"><b>here_is_stuff</b> <i>brain method</i></p>

The data to learn from.

`bro.here_is_stuff(learning)` · elsewhere: `fit(data)` · [ch. 5](/book/05-data)

<p class="entry" id="history-property"><b>history</b> <i>property</i></p>

How wrong it was after each round: `rounds`, `first`, `last`, `best`.

`bro.history.last` · elsewhere: `history` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="houses-built-in-data"><b>houses</b> <i>built-in data</i></p>

House prices, to guess a number.

`sb.datasets.houses()` · elsewhere: `California Housing` · [ch. 5](/book/05-data)

<p class="entry" id="how-sure-brain-method"><b>how_sure</b> <i>brain method</i></p>

How sure it is of each answer, in %.

`bro.how_sure(x)` · elsewhere: `predict_proba()` · [ch. 6](/book/06-did-it-really-learn)

<p class="entry" id="how-wrong-brain-method"><b>how_wrong</b> <i>brain method</i></p>

How wrong the brain is, as one number.

`bro.how_wrong(inputs, answers)` · elsewhere: `loss()` · [ch. 4](/book/04-building-a-brain)

## I

<p class="entry" id="ignore-negatives-activation"><b>ignore_negatives</b> <i>activation</i></p>

Replaces negative numbers with 0. That's all. The default.

`sb.neurons(128, then=sb.ignore_negatives)` · elsewhere: `relu` · [ch. 2](/book/02-neurons)

<p class="entry" id="image-function"><b>image</b> <i>function</i></p>

28 x 28 images. Add `colors=3` for colored ones. `bro.looks_at((28, 28))` says the same.

`sb.image(28, 28)` · elsewhere: `input()` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="into-percentages-activation"><b>into_percentages</b> <i>activation</i></p>

Turns scores into percentages that add up to 100%.

`sb.into_percentages` · elsewhere: `softmax` · [ch. 2](/book/02-neurons)

<p class="entry" id="item-numbers-method"><b>item</b> <i>numbers method</i></p>

The one number inside, as a Python number.

`x.item()` · elsewhere: `item()` · [ch. 1](/book/01-numbers)

<p class="entry" id="itself-kind-of-answer"><b>itself</b> <i>kind of answer</i></p>

The example itself: the brain learns to copy it through a narrow middle.

`bro.answers(sb.itself())` · elsewhere: `autoencoder` · [ch. 15](/book/15-copying-itself)

## J

<p class="entry" id="judged-by-brain-method"><b>judged_by</b> <i>brain method</i></p>

How mistakes are measured. Left out, the brain picks the judge that fits its answers.

`bro.judged_by("surprise")` · elsewhere: `loss=` · [ch. 4](/book/04-building-a-brain)

## K

<p class="entry" id="keep-brain-method"><b>keep</b> <i>brain method</i></p>

Keeps the brain in a `.smol` file (safetensors: opening it never runs code).

`bro.keep("digits.smol")` · elsewhere: `save()` · [ch. 7](/book/07-keeping-a-brain)

<p class="entry" id="keep-it-steady-layer"><b>keep_it_steady</b> <i>layer</i></p>

Gives each word's numbers an average of 0 and a spread of 1. `center=False` only divides by their size (RMSNorm).

`sb.keep_it_steady()` · elsewhere: `LayerNorm, RMSNorm` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="keep-numbers-function"><b>keep_numbers</b> <i>function</i></p>

Keeps only the numbers of a layer of your own.

`sb.keep_numbers(layer, "layer.smol")` · elsewhere: `save_weights()` · [ch. 7](/book/07-keeping-a-brain)

## L

<p class="entry" id="layer-class"><b>Layer</b> <i>class</i></p>

Your own layer: write its `think(self, x)`.

`class Doubler(sb.Layer):` · elsewhere: `nn.Module` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="layers-property"><b>layers</b> <i>property</i></p>

The brain's layers, as a list.

`bro.layers[:-1]` · elsewhere: `layers` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="learn-a-bit-more-language-model-method"><b>learn_a_bit_more</b> <i>language model method</i></p>

Learns a little more from a text, a folder, or (question, answer) pairs, with small changes on the side (LoRA). With `fit_in=`, on a squeezed model (QLoRA).

`llm.learn_a_bit_more("my_notes/", fit_in="100MB")` · elsewhere: `finetune(), LoRA, QLoRA` · [ch. 12](/book/12-learning-a-bit-more)

<p class="entry" id="learnable-layer-method"><b>learnable</b> <i>layer method</i></p>

Every number the layer can learn, those of the layers inside it included.

`layer.learnable()` · elsewhere: `parameters()` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="learns-like-brain-method"><b>learns_like</b> <i>brain method</i></p>

How the brain takes its steps: `"adam"` (the default), `"sgd"`, `"adamw"`.

`bro.learns_like("sgd")` · elsewhere: `optimizer=` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="less-noise-kind-of-answer"><b>less_noise</b> <i>kind of answer</i></p>

The clean image under some noise, in 100 levels of noise.

`bro.answers(sb.less_noise(steps=100))` · elsewhere: `diffusion (DDPM)` · [ch. 17](/book/17-making-things-up)

<p class="entry" id="log-numbers-method"><b>log</b> <i>numbers method</i></p>

The logarithm of each number.

`x.log()` · elsewhere: `log()` · [ch. 1](/book/01-numbers)

<p class="entry" id="looks-at-brain-method"><b>looks_at</b> <i>brain method</i></p>

What the brain looks at. Left out, the brain guesses it from the data.

`bro.looks_at(sb.image(28, 28))` · elsewhere: `input()` · [ch. 4](/book/04-building-a-brain)

## M

<p class="entry" id="make-chopper-function"><b>make_chopper</b> <i>function</i></p>

A chopper: one piece per letter, then the most common pairs glued together, up to 500 pieces (BPE).

`sb.make_chopper(text, pieces=500)` · elsewhere: `train_tokenizer()` · [ch. 11](/book/11-brains-that-write)

<p class="entry" id="make-it-fair-layer"><b>make_it_fair</b> <i>layer</i></p>

First layer: puts every column on the same scale, learned on the training data. `fill_missing=True` fills the holes with the column's average.

`sb.make_it_fair(fill_missing=True)` · elsewhere: `Normalization` · [ch. 5](/book/05-data)

<p class="entry" id="make-stuff-up-language-model-method"><b>make_stuff_up</b> <i>language model method</i></p>

Writes what comes next. Literally what a language model does. `weirdness=` is the temperature, `stop_at=` stops at some text, `live=True` prints as it goes.

`llm.make_stuff_up("ROMEO:", max_pieces=200, weirdness=0.8)` · elsewhere: `generate()` · [ch. 11](/book/11-brains-that-write)

<p class="entry" id="mash-layer"><b>mash</b> <i>layer</i></p>

The average of the words of a sentence: one list of numbers. The order is lost.

`sb.mash()` · elsewhere: `GlobalAveragePooling1D` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="max-numbers-method"><b>max</b> <i>numbers method</i></p>

The biggest number. Only the winner gets blamed.

`x.max(axis=0)` · elsewhere: `max()` · [ch. 1](/book/01-numbers)

<p class="entry" id="mean-numbers-method"><b>mean</b> <i>numbers method</i></p>

The average, of all the numbers or along one dimension.

`x.mean()` · elsewhere: `mean()` · [ch. 1](/book/01-numbers)

<p class="entry" id="memorizeditwarning-warning"><b>MemorizedItWarning</b> <i>warning</i></p>

Much better on what it learned from than on new examples: it learned by heart (overfitting).

[ch. 6](/book/06-did-it-really-learn)

<p class="entry" id="merge-what-it-learned-language-model-method"><b>merge_what_it_learned</b> <i>language model method</i></p>

Puts the small changes into the model itself.

`llm.merge_what_it_learned()` · elsewhere: `merge_lora()` · [ch. 12](/book/12-learning-a-bit-more)

<p class="entry" id="mess-with-it-layer"><b>mess_with_it</b> <i>layer</i></p>

First layer: while learning, moves, turns and zooms each image a little, at random. `.on(data)` makes a messed-up copy of some data, once.

`sb.mess_with_it(shift=2, rotate=10, zoom=0.1)` · elsewhere: `RandomAugment` · [ch. 8](/book/08-seeing-things)

<p class="entry" id="moliere-built-in-data"><b>moliere</b> <i>built-in data</i></p>

23 plays by Molière, in French, 1.4 million characters.

`sb.datasets.moliere()` · [ch. 13](/book/13-in-french)

## N

<p class="entry" id="neurons-layer"><b>neurons</b> <i>layer</i></p>

128 neurons, each connected to everything that comes in. `then=` picks the activation.

`sb.neurons(128)` · elsewhere: `Dense, Linear` · [ch. 2](/book/02-neurons)

<p class="entry" id="next-word-kind-of-answer"><b>next_word</b> <i>kind of answer</i></p>

The next piece of text, after each piece. `sb.Blabber` sets it up itself.

`sb.next_word(pieces)` · elsewhere: `language modeling` · [ch. 11](/book/11-brains-that-write)

<p class="entry" id="no-blame-function"><b>no_blame</b> <i>function</i></p>

Computes without keeping track of blame: faster, less memory.

`with sb.no_blame():` · elsewhere: `no_grad()` · [ch. 3](/book/03-being-wrong-less)

<p class="entry" id="noanswererror-error"><b>NoAnswerError</b> <i>error</i></p>

The brain doesn't know what to answer. `brain "x" knows how to look and think, but not what to answer.`

[ch. 4](/book/04-building-a-brain)

<p class="entry" id="nodataerror-error"><b>NoDataError</b> <i>error</i></p>

Learning without data. `be_wrong_less... with what? the brain has no data.`

[ch. 5](/book/05-data)

<p class="entry" id="nogpuerror-error"><b>NoGpuError</b> <i>error</i></p>

No graphics card to use. `smolbrain can't use a graphics card here: CuPy is not installed`

[ch. 14](/book/14-faster)

<p class="entry" id="notfounderror-error"><b>NotFoundError</b> <i>error</i></p>

A file or model that isn't there. `there is no file "digts.smol".`

[ch. 7](/book/07-keeping-a-brain)

<p class="entry" id="nothingtoblameerror-error"><b>NothingToBlameError</b> <i>error</i></p>

`find_who_to_blame()` with nothing to blame. `nothing here can be blamed: none of the numbers that made this one were created with blame_me=True.`

[ch. 3](/book/03-being-wrong-less)

<p class="entry" id="notkeptwarning-warning"><b>NotKeptWarning</b> <i>warning</i></p>

Something that can't go into a `.smol`, like your own judge. `its judge, my_judge, is your own function: a file can't hold a function, so it isn't kept.`

[ch. 7](/book/07-keeping-a-brain)

<p class="entry" id="notlearningwarning-warning"><b>NotLearningWarning</b> <i>warning</i></p>

Wrong by the same amount, or more, after many rounds. `wrong by about the same amount after 12 rounds (4.0278 at first, 4.0278 at the end).`

[ch. 4](/book/04-building-a-brain)

<p class="entry" id="numbers-function"><b>numbers</b> <i>function</i></p>

Makes a table of numbers (a tensor).

`sb.numbers([[1, 2], [3, 4]])` · elsewhere: `tensor` · [ch. 1](/book/01-numbers)

## O

<p class="entry" id="one-of-kind-of-answer"><b>one_of</b> <i>kind of answer</i></p>

One answer among several choices, with names or just a count: `sb.one_of(10)`.

`sb.one_of("cat", "dog")` · elsewhere: `classification` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="ones-function"><b>ones</b> <i>function</i></p>

A table full of 1.

`sb.ones(3, 4)` · elsewhere: `ones` · [ch. 1](/book/01-numbers)

<p class="entry" id="open-function"><b>open</b> <i>function</i></p>

Opens a kept brain.

`sb.open("digits.smol")` · elsewhere: `load()` · [ch. 7](/book/07-keeping-a-brain)

<p class="entry" id="open-numbers-function"><b>open_numbers</b> <i>function</i></p>

Puts them back.

`sb.open_numbers(layer, "layer.smol")` · elsewhere: `load_weights()` · [ch. 7](/book/07-keeping-a-brain)

## P

<p class="entry" id="pattern-finder-layer"><b>pattern_finder</b> <i>layer</i></p>

Looks for 32 patterns of 3 x 3 pixels everywhere in an image, and gives one map per pattern. `keep_size=True` keeps the size of the image, `step=2` halves it.

`sb.pattern_finder(32, size=3)` · elsewhere: `Conv2d` · [ch. 8](/book/08-seeing-things)

<p class="entry" id="pay-attention-layer"><b>pay_attention</b> <i>layer</i></p>

Each word asks a question, compares it with every word's label, and takes their contents. `only_looks_back=True` for a brain that writes, `share_labels=3` for GQA, `spins=True` for RoPE.

`sb.pay_attention(heads=4)` · elsewhere: `MultiHeadAttention` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="peek-function"><b>peek</b> <i>function</i></p>

Shows 5 examples. Images are drawn with letters.

`sb.peek(data, 5)` · elsewhere: `head()` · [ch. 5](/book/05-data)

<p class="entry" id="pick-data-method"><b>pick</b> <i>data method</i></p>

Some of the examples, by their numbers.

`data.pick(range(1000))` · elsewhere: `Subset` · [ch. 5](/book/05-data)

<p class="entry" id="plainsteps-class"><b>PlainSteps</b> <i>class</i></p>

Plain steps, always the same size.

`sb.PlainSteps` · elsewhere: `SGD` · [ch. 3](/book/03-being-wrong-less)

<p class="entry" id="position-tag-layer"><b>position_tag</b> <i>layer</i></p>

Adds to each word a learned list of numbers for its place. Without it, attention doesn't see the order.

`sb.position_tag()` · elsewhere: `PositionalEmbedding` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="pretend-bigger-bites-brain-method"><b>pretend_bigger_bites</b> <i>brain method</i></p>

One step every 4 batches: the steps of a 4 times bigger batch, the memory of a small one.

`bro.pretend_bigger_bites(4)` · elsewhere: `gradient_accumulation()` · [ch. 9](/book/09-doing-more-with-less)

<p class="entry" id="prove-it-brain-method"><b>prove_it</b> <i>brain method</i></p>

The score on data it never learned from, next to the score of a brain that always gives the most common answer.

`bro.prove_it(later)` · elsewhere: `evaluate()` · [ch. 6](/book/06-did-it-really-learn)

## R

<p class="entry" id="random-function"><b>random</b> <i>function</i></p>

A table of random numbers, around 0.

`sb.random(3, 4)` · elsewhere: `randn` · [ch. 1](/book/01-numbers)

<p class="entry" id="remember-layer-method"><b>remember</b> <i>layer method</i></p>

Puts back numbers given by `what_it_knows`.

`layer.remember(numbers)` · elsewhere: `load_state_dict()` · [ch. 7](/book/07-keeping-a-brain)

<p class="entry" id="remember-up-to-language-model-method"><b>remember_up_to</b> <i>language model method</i></p>

How many pieces of text it remembers.

`llm.remember_up_to(2048)` · elsewhere: `context_length` · [ch. 12](/book/12-learning-a-bit-more)

<p class="entry" id="remembers-order-layer"><b>remembers_order</b> <i>layer</i></p>

Reads a sentence in order, one word at a time, and keeps a 64-number summary. `kind="simple"` has no gates, `every_step=True` gives the memory after each word.

`sb.remembers_order(64)` · elsewhere: `GRU, RNN` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="reshape-numbers-method"><b>reshape</b> <i>numbers method</i></p>

Changes the shape, keeps the numbers.

`x.reshape(4, 3)` · elsewhere: `reshape()` · [ch. 1](/book/01-numbers)

<p class="entry" id="right-answers-data-method"><b>right_answers</b> <i>data method</i></p>

The right answers, in the same words as `bro.guess()`.

`data.right_answers()` · elsewhere: `y` · [ch. 5](/book/05-data)

<p class="entry" id="run-on-function"><b>run_on</b> <i>function</i></p>

Picks what computes: `"native"` (NumPy and a little C), `"numpy"`, or `"gpu"` (an NVIDIA graphics card, through CuPy). `"auto"` picks for you.

`sb.run_on("gpu")` · elsewhere: `set_backend()` · [ch. 14](/book/14-faster)

## S

<p class="entry" id="same-luck-function"><b>same_luck</b> <i>function</i></p>

The same luck every time: the same results.

`sb.same_luck(42)` · elsewhere: `seed()` · [ch. 3](/book/03-being-wrong-less)

<p class="entry" id="school-built-in-data"><b>school</b> <i>built-in data</i></p>

A graph: 400 pupils, their tastes, their friendships, and their club among 4.

`sb.datasets.school()` · [ch. 16](/book/16-who-knows-whom)

<p class="entry" id="sentences-function"><b>sentences</b> <i>function</i></p>

Sentences of up to 20 words, as numbers from the vocabulary.

`sb.sentences(20, vocabulary)` · elsewhere: `input()` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="shakespeare-built-in-data"><b>shakespeare</b> <i>built-in data</i></p>

Shakespeare's plays, 1.1 million characters.

`sb.datasets.shakespeare()` · elsewhere: `TinyShakespeare` · [ch. 11](/book/11-brains-that-write)

<p class="entry" id="shape-property"><b>shape</b> <i>property</i></p>

The shape of the table: `(3, 4)` is 3 rows of 4.

`x.shape` · elsewhere: `shape` · [ch. 1](/book/01-numbers)

<p class="entry" id="shortcut-layer"><b>shortcut</b> <i>layer</i></p>

Adds what comes in to what its layers give. Helps deep brains learn.

`sb.shortcut(*layers)` · elsewhere: `Residual` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="show-me-inside-brain-method"><b>show_me_inside</b> <i>brain method</i></p>

The layers, how many numbers each one learns, and the size of the brain.

`bro.show_me_inside()` · elsewhere: `summary()` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="show-progress-brain-method"><b>show_progress</b> <i>brain method</i></p>

Draws how wrong it was, round after round.

`bro.show_progress()` · elsewhere: `plot_history()` · [ch. 6](/book/06-did-it-really-learn)

<p class="entry" id="shrink-layer"><b>shrink</b> <i>layer</i></p>

Keeps the biggest number of each 2 x 2 square: the image is half as wide and half as high.

`sb.shrink(2)` · elsewhere: `MaxPool2d` · [ch. 8](/book/08-seeing-things)

<p class="entry" id="shuffle-function"><b>shuffle</b> <i>function</i></p>

Mixes the examples up.

`sb.shuffle(data)` · elsewhere: `shuffle()` · [ch. 5](/book/05-data)

<p class="entry" id="size-property"><b>size</b> <i>property</i></p>

How many numbers the table holds.

`x.size` · elsewhere: `numel()` · [ch. 1](/book/01-numbers)

<p class="entry" id="slow-down-over-time-brain-method"><b>slow_down_over_time</b> <i>brain method</i></p>

Smaller and smaller steps as learning goes on.

`bro.slow_down_over_time()` · elsewhere: `lr_scheduler` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="smartsteps-class"><b>SmartSteps</b> <i>class</i></p>

Steps that adapt to each number. The default.

`sb.SmartSteps` · elsewhere: `Adam` · [ch. 3](/book/03-being-wrong-less)

<p class="entry" id="smooth-ignore-negatives-activation"><b>smooth_ignore_negatives</b> <i>activation</i></p>

The same, gently.

`sb.smooth_ignore_negatives` · elsewhere: `gelu` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="some-of-kind-of-answer"><b>some_of</b> <i>kind of answer</i></p>

Several of 5 choices at once.

`sb.some_of(5)` · elsewhere: `multi-label` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="split-function"><b>split</b> <i>function</i></p>

Keeps 20% of the data aside, to test later. On a text, keeps the end.

`sb.split(data, keep_for_later=0.2)` · elsewhere: `train_test_split()` · [ch. 5](/book/05-data)

<p class="entry" id="squared-error-judge"><b>squared_error</b> <i>judge</i></p>

The gap between the guess and the answer, squared. For numbers.

`sb.squared_error` · elsewhere: `mse` · [ch. 3](/book/03-being-wrong-less)

<p class="entry" id="squash01-activation"><b>squash01</b> <i>activation</i></p>

Squashes everything between 0 and 1.

`sb.squash01` · elsewhere: `sigmoid` · [ch. 2](/book/02-neurons)

<p class="entry" id="squash-both-ways-activation"><b>squash_both_ways</b> <i>activation</i></p>

Squashes everything between -1 and 1.

`sb.squash_both_ways` · elsewhere: `tanh` · [ch. 2](/book/02-neurons)

<p class="entry" id="squeeze-brain-method"><b>squeeze</b> <i>brain method</i></p>

Stores each number in 16, 8 or 4 bits: 2, 4 or about 7 times smaller. It still answers, but no longer learns.

`bro.squeeze(8)` · elsewhere: `quantize()` · [ch. 9](/book/09-doing-more-with-less)

<p class="entry" id="stack-function"><b>stack</b> <i>function</i></p>

Piles tables of the same shape along a new dimension.

`sb.stack([a, b], axis=1)` · elsewhere: `torch.stack` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="stop-when-bored-brain-method"><b>stop_when_bored</b> <i>brain method</i></p>

Stops when it hasn't got better for 3 rounds.

`bro.stop_when_bored(patience=3)` · elsewhere: `early_stopping()` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="sum-numbers-method"><b>sum</b> <i>numbers method</i></p>

Adds the numbers up, all of them or along one dimension.

`x.sum(axis=0)` · elsewhere: `sum()` · [ch. 1](/book/01-numbers)

<p class="entry" id="summon-function"><b>summon</b> <i>function</i></p>

A language model someone else trained: SmolLM2-135M-Instruct, 135 million numbers, that can chat.

`sb.summon("smollm2-135m")` · elsewhere: `from_pretrained()` · [ch. 12](/book/12-learning-a-bit-more)

<p class="entry" id="surprise-judge"><b>surprise</b> <i>judge</i></p>

How surprised the brain is by the right answer. For choices.

`sb.surprise` · elsewhere: `cross_entropy` · [ch. 3](/book/03-being-wrong-less)

<p class="entry" id="swish-activation"><b>swish</b> <i>activation</i></p>

Each number times `squash01` of itself.

`sb.swish` · elsewhere: `silu` · [ch. 12](/book/12-learning-a-bit-more)

## T

<p class="entry" id="talk-language-model-method"><b>talk</b> <i>language model method</i></p>

A conversation in the terminal.

`llm.talk()` · elsewhere: `chat()` · [ch. 12](/book/12-learning-a-bit-more)

<p class="entry" id="talk-with-language-model-method"><b>talk_with</b> <i>language model method</i></p>

Answers a question, or carries on a conversation.

`llm.talk_with("What is the capital of France?")` · elsewhere: `chat(messages)` · [ch. 12](/book/12-learning-a-bit-more)

<p class="entry" id="tanh-numbers-method"><b>tanh</b> <i>numbers method</i></p>

Squashes each number between -1 and 1.

`x.tanh()` · elsewhere: `tanh()` · [ch. 1](/book/01-numbers)

<p class="entry" id="think-layer-method"><b>think</b> <i>layer method</i></p>

What a layer does to what comes in. `layer(x)` calls it.

`def think(self, x):` · elsewhere: `forward()` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="thinking-block-layer"><b>thinking_block</b> <i>layer</i></p>

A transformer block: attention, then neurons on each word, with `keep_it_steady` and shortcuts. `gated=True` for SwiGLU.

`sb.thinking_block(heads=4)` · elsewhere: `TransformerBlock` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="thinks-with-brain-method"><b>thinks_with</b> <i>brain method</i></p>

The layers, in order. A plain number is that many neurons.

`bro.thinks_with(sb.flatten(), 128, 64)` · elsewhere: `layers` · [ch. 4](/book/04-building-a-brain)

<p class="entry" id="to-folder-function"><b>to_folder</b> <i>function</i></p>

Writes the images as PNG files, one folder per answer.

`sb.to_folder(data, "some_digits/")` · elsewhere: `save_images()` · [ch. 8](/book/08-seeing-things)

<p class="entry" id="tolist-numbers-method"><b>tolist</b> <i>numbers method</i></p>

The numbers, as Python lists.

`x.tolist()` · elsewhere: `tolist()` · [ch. 1](/book/01-numbers)

<p class="entry" id="toobigerror-error"><b>TooBigError</b> <i>error</i></p>

Not enough memory. `brain "big" doesn't fit in 1.0 KB, even squeezed to 4 bits: it still takes 566.4 KB.`

[ch. 9](/book/09-doing-more-with-less)

<p class="entry" id="touch-again-brain-method"><b>touch_again</b> <i>brain method</i></p>

They learn again.

`bro.touch_again()` · elsewhere: `unfreeze()` · [ch. 12](/book/12-learning-a-bit-more)

<p class="entry" id="transpose-numbers-method"><b>transpose</b> <i>numbers method</i></p>

Rows become columns.

`x.T` · elsewhere: `transpose(), .T` · [ch. 1](/book/01-numbers)

## U

<p class="entry" id="unchop-language-model-method"><b>unchop</b> <i>language model method</i></p>

Glues pieces back into text.

`llm.unchop(pieces)` · elsewhere: `detokenize()` · [ch. 11](/book/11-brains-that-write)

<p class="entry" id="unshrink-layer"><b>unshrink</b> <i>layer</i></p>

The opposite of `shrink`: each pixel becomes a 2 x 2 square.

`sb.unshrink(2)` · elsewhere: `Upsample` · [ch. 15](/book/15-copying-itself)

## V

<p class="entry" id="vocabulary-property"><b>vocabulary</b> <i>property</i></p>

Every word, in the order of their numbers. `""` fills short sentences, `"?"` stands for unknown words.

`data.vocabulary` · elsewhere: `vocab` · [ch. 10](/book/10-paying-attention)

## W

<p class="entry" id="weigh-brain-method"><b>weigh</b> <i>brain method</i></p>

The size of the brain, in memory and on disk.

`bro.weigh()` · elsewhere: `size()` · [ch. 7](/book/07-keeping-a-brain)

<p class="entry" id="what-can-i-afford-function"><b>what_can_i_afford</b> <i>function</i></p>

The memory (total and free), the cores and the system.

`sb.what_can_i_afford()` · elsewhere: `system_info()` · [ch. 9](/book/09-doing-more-with-less)

<p class="entry" id="what-it-knows-layer-method"><b>what_it_knows</b> <i>layer method</i></p>

Every number the layer learned, by name.

`layer.what_it_knows()` · elsewhere: `state_dict()` · [ch. 7](/book/07-keeping-a-brain)

<p class="entry" id="what-it-looks-at-brain-method"><b>what_it_looks_at</b> <i>brain method</i></p>

Which parts of an image counted.

`bro.what_it_looks_at(image)` · elsewhere: `saliency_map()` · [ch. 6](/book/06-did-it-really-learn)

<p class="entry" id="what-it-sees-brain-method"><b>what_it_sees</b> <i>brain method</i></p>

Draws the maps of a `pattern_finder`: where it found each pattern.

`bro.what_it_sees(image)` · elsewhere: `feature_maps()` · [ch. 8](/book/08-seeing-things)

<p class="entry" id="where-it-fails-brain-method"><b>where_it_fails</b> <i>brain method</i></p>

What it mixes up: the 4s taken for 9s.

`bro.where_it_fails(later)` · elsewhere: `confusion_matrix()` · [ch. 6](/book/06-did-it-really-learn)

<p class="entry" id="who-did-it-built-in-data"><b>who_did_it</b> <i>built-in data</i></p>

10,000 small sentences about two animals: which one did it? Only the order of the words says.

`sb.datasets.who_did_it()` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="who-looks-at-whom-brain-method"><b>who_looks_at_whom</b> <i>brain method</i></p>

How much each word looked at each word, in %.

`bro.who_looks_at_whom("the dog was seen by the cat")` · elsewhere: `attention_map()` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="why-brain-method"><b>why</b> <i>brain method</i></p>

Explains every choice it made on its own.

`bro.why()` · elsewhere: `explain()` · [ch. 6](/book/06-did-it-really-learn)

<p class="entry" id="windows-numbers-method"><b>windows</b> <i>numbers method</i></p>

Every 3 x 3 square of a batch of images. A pixel in several squares is blamed by each of them.

`x.windows(3, step=1, pad=0)` · elsewhere: `unfold()` · [ch. 8](/book/08-seeing-things)

<p class="entry" id="word-to-numbers-layer"><b>word_to_numbers</b> <i>layer</i></p>

Gives each word a list of 64 numbers, learned.

`sb.word_to_numbers(64)` · elsewhere: `Embedding` · [ch. 10](/book/10-paying-attention)

<p class="entry" id="worst-guesses-brain-method"><b>worst_guesses</b> <i>brain method</i></p>

The 10 examples it got most wrong.

`bro.worst_guesses(later, 10)` · elsewhere: `top_errors()` · [ch. 6](/book/06-did-it-really-learn)

<p class="entry" id="wrongjudgeerror-error"><b>WrongJudgeError</b> <i>error</i></p>

The judge doesn't fit the answers. `squared_error can't judge a brain that answers one of 3 choices.`

[ch. 4](/book/04-building-a-brain)

<p class="entry" id="wrongshapeerror-error"><b>WrongShapeError</b> <i>error</i></p>

What came in doesn't have the expected shape. `brain "flowers" looks at 4 columns, but got examples of shape (3,).`

[ch. 4](/book/04-building-a-brain)

<p class="entry" id="wrongthingerror-error"><b>WrongThingError</b> <i>error</i></p>

The wrong kind of thing, like a function instead of a layer. `thinks_with() needs layers, got <function squash01>.`

[ch. 4](/book/04-building-a-brain)

## Y

<p class="entry" id="yes-no-surprise-judge"><b>yes_no_surprise</b> <i>judge</i></p>

The same, for yes or no.

`sb.yes_no_surprise` · elsewhere: `binary_cross_entropy` · [ch. 3](/book/03-being-wrong-less)

<p class="entry" id="yes-or-no-kind-of-answer"><b>yes_or_no</b> <i>kind of answer</i></p>

Yes or no.

`sb.yes_or_no()` · elsewhere: `binary classification` · [ch. 4](/book/04-building-a-brain)

## Z

<p class="entry" id="zeros-function"><b>zeros</b> <i>function</i></p>

A table full of 0. `sb.ones` fills it with 1.

`sb.zeros(3, 4)` · elsewhere: `zeros` · [ch. 1](/book/01-numbers)

## From PyTorch to smolbrain

| Elsewhere | In smolbrain |
|---|---|
| .T | [`transpose`](#transpose-numbers-method) |
| Adam | [`SmartSteps`](#smartsteps-class) |
| attention_map() | [`who_looks_at_whom`](#who-looks-at-whom-brain-method) |
| autoencoder | [`itself`](#itself-kind-of-answer) |
| autoencoder, VAE | [`itself`](#itself-kind-of-answer), [`fuzzy_middle`](#fuzzy-middle-layer) |
| backward() | [`find_who_to_blame`](#find-who-to-blame-numbers-method) |
| batch size | [`be_wrong_less`](#be-wrong-less-brain-method) |
| binary classification | [`yes_or_no`](#yes-or-no-kind-of-answer) |
| binary_cross_entropy | [`yes_no_surprise`](#yes-no-surprise-judge) |
| California Housing | [`houses`](#houses-built-in-data) |
| chat() | [`talk`](#talk-language-model-method) |
| chat(messages) | [`talk_with`](#talk-with-language-model-method) |
| classification | [`one_of`](#one-of-kind-of-answer) |
| clip_gradients() | [`calm_down`](#calm-down-brain-method) |
| CNN (convolutional network) | [`pattern_finder`](#pattern-finder-layer), [`shrink`](#shrink-layer) |
| confusion_matrix() | [`where_it_fails`](#where-it-fails-brain-method) |
| context_length | [`remember_up_to`](#remember-up-to-language-model-method) |
| Conv2d | [`pattern_finder`](#pattern-finder-layer) |
| count_tokens() | [`count_pieces`](#count-pieces-language-model-method) |
| cross_entropy | [`surprise`](#surprise-judge) |
| data | [`data`](#data-property) |
| Data (PyG) | [`from_graph`](#from-graph-function) |
| Dataset | [`Dataset`](#dataset-class) |
| dataset[i] | [`example`](#example-data-method) |
| Dense | [`neurons`](#neurons-layer) |
| detokenize() | [`unchop`](#unchop-language-model-method) |
| diffusion | [`less_noise`](#less-noise-kind-of-answer), [`dream`](#dream-brain-method) |
| diffusion (DDPM) | [`less_noise`](#less-noise-kind-of-answer) |
| dropout() | [`forget_on_purpose`](#forget-on-purpose-brain-method) |
| dtype | [`dtype`](#dtype-property) |
| early_stopping() | [`stop_when_bored`](#stop-when-bored-brain-method) |
| Embedding | [`word_to_numbers`](#word-to-numbers-layer) |
| epoch | [`be_wrong_less`](#be-wrong-less-brain-method) |
| estimate_memory() | [`budget`](#budget-brain-method) |
| evaluate() | [`prove_it`](#prove-it-brain-method) |
| exp() | [`exp`](#exp-numbers-method) |
| explain() | [`why`](#why-brain-method) |
| FashionMNIST | [`clothes`](#clothes-built-in-data) |
| feature_maps() | [`what_it_sees`](#what-it-sees-brain-method) |
| fine-tuning | [`learn_a_bit_more`](#learn-a-bit-more-language-model-method), [`dont_touch`](#dont-touch-brain-method) |
| finetune() | [`learn_a_bit_more`](#learn-a-bit-more-language-model-method) |
| fit() | [`be_wrong_less`](#be-wrong-less-brain-method) |
| fit(data) | [`here_is_stuff`](#here-is-stuff-brain-method) |
| Flatten | [`flatten`](#flatten-numbers-method) |
| flatten() | [`flatten`](#flatten-numbers-method) |
| forward() | [`think`](#think-layer-method) |
| freeze() | [`dont_touch`](#dont-touch-brain-method) |
| from_pretrained() | [`summon`](#summon-function) |
| GAN | [`forger_and_detective`](#forger-and-detective-function) |
| GCNConv | [`ask_the_neighbors`](#ask-the-neighbors-layer) |
| gelu | [`smooth_ignore_negatives`](#smooth-ignore-negatives-activation) |
| generate() | [`make_stuff_up`](#make-stuff-up-language-model-method) |
| GlobalAveragePooling1D | [`mash`](#mash-layer) |
| GNN, GCN | [`from_graph`](#from-graph-function), [`ask_the_neighbors`](#ask-the-neighbors-layer) |
| GPT | [`Blabber`](#blabber-class) |
| grad | [`blame`](#blame-property) |
| gradient | [`blame`](#blame-property), [`find_who_to_blame`](#find-who-to-blame-numbers-method) |
| gradient_accumulation() | [`pretend_bigger_bites`](#pretend-bigger-bites-brain-method) |
| GRU | [`remembers_order`](#remembers-order-layer) |
| head() | [`peek`](#peek-function) |
| history | [`history`](#history-property) |
| ImageFolder | [`from_folder`](#from-folder-function) |
| input() | [`looks_at`](#looks-at-brain-method), [`columns`](#columns-function), [`image`](#image-function), [`sentences`](#sentences-function) |
| Iris | [`flowers`](#flowers-built-in-data) |
| item() | [`item`](#item-numbers-method) |
| language modeling | [`next_word`](#next-word-kind-of-answer) |
| LayerNorm | [`keep_it_steady`](#keep-it-steady-layer) |
| layers | [`thinks_with`](#thinks-with-brain-method), [`layers`](#layers-property) |
| learning rate | [`be_wrong_less`](#be-wrong-less-brain-method), [`learns_like`](#learns-like-brain-method) |
| Linear | [`neurons`](#neurons-layer) |
| LLM, GPT | [`Blabber`](#blabber-class), [`summon`](#summon-function) |
| load() | [`open`](#open-function) |
| load_state_dict() | [`remember`](#remember-layer-method) |
| load_weights() | [`open_numbers`](#open-numbers-function) |
| log() | [`log`](#log-numbers-method) |
| LoRA | [`learn_a_bit_more`](#learn-a-bit-more-language-model-method) |
| loss() | [`how_wrong`](#how-wrong-brain-method) |
| loss= | [`judged_by`](#judged-by-brain-method) |
| lr_scheduler | [`slow_down_over_time`](#slow-down-over-time-brain-method) |
| max() | [`max`](#max-numbers-method) |
| MaxPool2d | [`shrink`](#shrink-layer) |
| mean() | [`mean`](#mean-numbers-method) |
| merge_lora() | [`merge_what_it_learned`](#merge-what-it-learned-language-model-method) |
| MLP (multilayer perceptron) | [`neurons`](#neurons-layer) |
| MNIST | [`digits`](#digits-built-in-data) |
| Model | [`Brain`](#brain-class) |
| mse | [`squared_error`](#squared-error-judge) |
| multi-label | [`some_of`](#some-of-kind-of-answer) |
| MultiHeadAttention | [`pay_attention`](#pay-attention-layer) |
| nn.Module | [`Layer`](#layer-class) |
| no_grad() | [`no_blame`](#no-blame-function) |
| Normalization | [`make_it_fair`](#make-it-fair-layer) |
| numel() | [`size`](#size-property) |
| ones | [`ones`](#ones-function) |
| optimizer= | [`learns_like`](#learns-like-brain-method) |
| output() | [`answers`](#answers-brain-method) |
| overfitting | [`forget_on_purpose`](#forget-on-purpose-brain-method), [`MemorizedItWarning`](#memorizeditwarning-warning) |
| parameters() | [`learnable`](#learnable-layer-method) |
| plot_history() | [`show_progress`](#show-progress-brain-method) |
| PositionalEmbedding | [`position_tag`](#position-tag-layer) |
| predict() | [`guess`](#guess-brain-method) |
| predict_proba() | [`how_sure`](#how-sure-brain-method) |
| QLoRA | [`learn_a_bit_more`](#learn-a-bit-more-language-model-method) |
| quantization | [`squeeze`](#squeeze-brain-method), [`fit_in`](#fit-in-brain-method) |
| quantize() | [`squeeze`](#squeeze-brain-method) |
| randn | [`random`](#random-function) |
| RandomAugment | [`mess_with_it`](#mess-with-it-layer) |
| read_csv() | [`from_csv`](#from-csv-function) |
| reconstruct() | [`copies_of`](#copies-of-brain-method) |
| regression | [`a_number`](#a-number-kind-of-answer) |
| relu | [`ignore_negatives`](#ignore-negatives-activation) |
| Reparameterize (VAE) | [`fuzzy_middle`](#fuzzy-middle-layer) |
| reshape() | [`reshape`](#reshape-numbers-method) |
| Residual | [`shortcut`](#shortcut-layer) |
| RMSNorm | [`keep_it_steady`](#keep-it-steady-layer) |
| RNN | [`remembers_order`](#remembers-order-layer) |
| RNN, GRU | [`remembers_order`](#remembers-order-layer) |
| saliency_map() | [`what_it_looks_at`](#what-it-looks-at-brain-method) |
| sample() | [`dream`](#dream-brain-method) |
| save() | [`keep`](#keep-brain-method) |
| save_images() | [`to_folder`](#to-folder-function) |
| save_weights() | [`keep_numbers`](#keep-numbers-function) |
| seed() | [`same_luck`](#same-luck-function) |
| set_backend() | [`run_on`](#run-on-function) |
| SGD | [`PlainSteps`](#plainsteps-class) |
| shape | [`shape`](#shape-property) |
| shuffle() | [`shuffle`](#shuffle-function) |
| sigmoid | [`squash01`](#squash01-activation) |
| silu | [`swish`](#swish-activation) |
| size() | [`weigh`](#weigh-brain-method) |
| softmax | [`into_percentages`](#into-percentages-activation) |
| state_dict() | [`what_it_knows`](#what-it-knows-layer-method) |
| Subset | [`pick`](#pick-data-method) |
| sum() | [`sum`](#sum-numbers-method) |
| summary() | [`show_me_inside`](#show-me-inside-brain-method) |
| system prompt | [`act_like`](#act-like-language-model-method) |
| system_info() | [`what_can_i_afford`](#what-can-i-afford-function) |
| tanh | [`squash_both_ways`](#squash-both-ways-activation) |
| tanh() | [`tanh`](#tanh-numbers-method) |
| temperature | [`make_stuff_up`](#make-stuff-up-language-model-method) |
| tensor | [`numbers`](#numbers-function) |
| TensorDataset | [`from_lists`](#from-lists-function) |
| TextDataset | [`from_text`](#from-text-function) |
| TextVectorization | [`from_sentences`](#from-sentences-function) |
| TinyShakespeare | [`shakespeare`](#shakespeare-built-in-data) |
| tokenize() | [`chop`](#chop-language-model-method) |
| tokenizer, BPE | [`make_chopper`](#make-chopper-function), [`chop`](#chop-language-model-method) |
| tolist() | [`tolist`](#tolist-numbers-method) |
| top_errors() | [`worst_guesses`](#worst-guesses-brain-method) |
| torch.stack | [`stack`](#stack-function) |
| train() | [`be_wrong_less`](#be-wrong-less-brain-method) |
| train_test_split() | [`split`](#split-function) |
| train_tokenizer() | [`make_chopper`](#make-chopper-function) |
| transformer | [`thinking_block`](#thinking-block-layer), [`pay_attention`](#pay-attention-layer) |
| TransformerBlock | [`thinking_block`](#thinking-block-layer) |
| transpose() | [`transpose`](#transpose-numbers-method) |
| unfold() | [`windows`](#windows-numbers-method) |
| unfreeze() | [`touch_again`](#touch-again-brain-method) |
| Upsample | [`unshrink`](#unshrink-layer) |
| vocab | [`vocabulary`](#vocabulary-property) |
| y | [`right_answers`](#right-answers-data-method) |
| zero_grad() | [`forget_blame`](#forget-blame-numbers-method) |
| zeros | [`zeros`](#zeros-function) |
