# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.3.0] - 2026-12-06

smolbrain speaks French, errors included, and the site gets new dictionaries.

### Added

- Messages in French: under `smolbrain.fr`, errors and warnings now speak French, not only
  their names. A catalog (`smolbrain/fr/messages.py`) keeps each English sentence as written
  in the code, holes included, with its French twin; what fills a hole is translated too.
  A test reads the code and fails if a sentence is missing. Chapter 13 explains it.

### Changed

- Under `smolbrain.fr`, the advice line starts with `essaie :` instead of `try:`.
- The dictionaries (English and French) are real dictionaries: 164 entries from A to Z,
  each checked against the code, and an index from PyTorch names. Twelve listed functions
  that never existed are gone.
- The site: a home page in the logo's pixels, and changing language goes to the page's
  twin instead of a 404.

### Removed

- Eight empty modules for functions never written (`efficiency.checkpointing`,
  `distillation`, `lazy`, `pruning`, `precision`, `accumulation`, `storage.export`,
  `hardware.devices`).

## [0.2.0] - 2026-12-05

A graphics card engine, a bridge to PyTorch, and benchmarks.

### Added

- A graphics card engine: `sb.run_on("gpu")` (also `"cuda"`; in French
  `sb.tourner_sur("carte_graphique")`) computes on an NVIDIA card through CuPy. It is an
  extra: `pip install smolbrain[gpu]` (CuPy 14 with the CUDA libraries,
  `cupy-cuda12x[ctk]`), or `smolbrain[cuda13]` for CUDA 13.
  - The random numbers stay NumPy's, so `sb.same_luck(7)` gives the same brain on every
    engine.
  - Choosing it tries the card once, so a missing CUDA library is found right away. No
    card, no CuPy, or two CuPy packages at once raise `NoGpuError`, saying what to install
    or remove. `"auto"` never picks the card; `"mps"` and the like say it's NVIDIA only.
  - Numbers made before `sb.run_on("gpu")` meeting numbers made after it raise
    `WrongThingError`, which says to choose the engine first.
  - On a Tesla T4, the digits brain learns in 3.3 s at 512 examples a bite, against 5.0 s
    on the processor (same score); at 32 a bite, the card is slower. Chapter 14 explains it.
- "After the book: from smolbrain to PyTorch", in English and in French: the same brain in
  both, the names side by side, the traps, moving a smolbrain brain into PyTorch (same
  score, 97.78 %), and Hugging Face for language models. The README, the home pages and the
  book now say plainly that smolbrain is made to learn, and PyTorch is for serious projects.
- `benchmarks/`: smolbrain against micrograd, tinygrad and PyTorch on MNIST, SmolLM2
  against Hugging Face `transformers` (same tokens, same words, scores within 0.0001), and
  `colab_gpu.ipynb` to run them on Google Colab, with the T4 results.

### Changed

- `sb.what_can_i_afford()` says `graphics card: not used (unless sb.run_on("gpu"))`.

## [0.1.0] - 2026-12-05

First release on PyPI: `pip install smolbrain`. The book is complete (chapters 1 to 17).

### Added

- Chapter 17, "Making things up": `sb.less_noise(steps=100)` (also `diffusion`) is an
  answer for brains that learn to take noise away. While learning, each picture gets a
  random amount of noise, and its level as one more row of pixels; the brain answers the
  clean picture. `bro.dream(count)` then starts from pure noise and cleans it `steps`
  times; `bro.dream(count, every=25)` also gives the pictures along the way.
  `sb.forger_and_detective(forger, detective, ideas=16, step=0.0002)` (also `GAN`) makes
  two brains learn against each other: `duel.be_wrong_less(data)`, then `duel.dream(8)`.
  The detective learns to say "real" at 90% at most. French: `sb.moins_de_bruit`,
  `sb.faussaire_et_detective`, `cerveau.rever(4, tous_les=25)`.

- Chapter 16, "Who knows whom": `sb.from_graph(points, links, answers)` makes a dataset
  of a graph (`GraphData`); `None` marks the answers nobody knows, and `split` hides
  answers without cutting the graph. `sb.ask_the_neighbors(count)` (also `GCNConv`,
  `GraphConv`) averages each point with its neighbors, then thinks with neurons. A graph
  is learned whole, in one bite. `sb.datasets.school()`: 400 pupils, their likes, their
  friendships and their club, made up by smolbrain (`same_club=`, `friends=`).

- Chapter 15, "Copying itself": `bro.answers(sb.itself())` (also `autoencoder`) makes a
  brain whose answer is its own input: no answers needed. `bro.copies_of(data)` (also
  `reconstruct`). `sb.fuzzy_middle(size)` (also `Reparameterize`) gives a VAE, and
  `bro.dream(count)` (also `sample`) invents new examples from it. `sb.unshrink(2)`
  (also `Upsample`, `UpSampling2D`) is the opposite of `shrink`. Any layer can add its
  own cost while learning with `self.also_wrong_by(cost)`.

- Chapter 14, "Faster": a native engine. `sb.run_on("auto" | "native" | "numpy")` (also
  `set_backend`) chooses what does the math, and `sb.engine()` says which one runs.
  `native` compiles `backend/kernels.c` (plain C99, no library) once with the machine's
  C compiler (`$CC`, cc, gcc or clang) into the cache folder, and loads it with ctypes.
  Squeezed tables (8 and 4 bits) are multiplied straight from their packed bytes for up
  to 4 examples at once, and unpacked in one pass otherwise; everything else stays
  NumPy. Without a compiler, `auto` says why and keeps NumPy. `"gpu"` raises
  `NoGpuError`. Switching engines keeps the random numbers where they were.
- `x @ squeezed` and `squeezed[words]` go through the engine: a table squeezed to 4 bits
  is never unpacked whole to pick a few rows, or to multiply one example.
- French: `sb.tourner_sur("natif")`, `sb.moteur()`. Word values are translated when
  given without their setting's name, too.

- Chapter 13, "In French": `import smolbrain.fr as sb` gives every existing function,
  class, method and setting its French name from the dictionary (`sb.Cerveau`,
  `bro.se_tromper_moins(fois=3)`, `sb.Bavard(taille="minuscule")`), with the English
  names still working and mixable. French methods are put on the English classes, so a
  brain from `sb.ouvrir` or `sb.invoquer` speaks French too. Errors and warnings come out
  as their French twins (`ErreurPasDeDonnees`, `AlerteParCoeur`...), with the names in
  their advice translated; the sentences stay in English. `sb.Couche` for your own
  layers, with `reflechir(self, x)`. New twins: `ErreurMauvaisFichier`, `AlertePasGarde`.
- `sb.datasets.moliere()`: 23 of Molière's plays in French, 1,390,146 characters, from his
  complete works on Project Gutenberg, without the editor's notes.

- Chapter 12, "Learning a bit more": `sb.summon("smollm2-135m")` (also
  `from_pretrained`) downloads SmolLM2-135M-Instruct (Hugging Face, Apache 2.0) and puts
  its numbers in smolbrain's own layers; any Llama-like model can be summoned from a
  folder with `config.json`, `tokenizer.json` and `model.safetensors` (bfloat16 is read).
- Conversations: `bro.talk_with(conversation)`, `bro.talk()` in the terminal,
  `chat_with()` (`chat`), `act_like(role)` (`system_prompt`), `remember_up_to(pieces)`
  (`context_length`). The ChatML chat template; the brain stops at its end piece.
- LoRA: `bro.learn_a_bit_more(text | folder | (question, answer) pairs, times=, rank=8,
  where=("questions", "contents"), window=, fit_in=)` (also `finetune`); QLoRA with
  `fit_in=`; `merge_what_it_learned()` (`merge_lora`); `sb.LittleChange`. From pairs, only
  the answers are learned.
- `bro.dont_touch(*layers)` (`freeze`) and `bro.touch_again()` (`unfreeze`).
- `bro.squeeze(4)`: 4-bit weights with a scale per group of 32; `fit_in` tries it last.
- What real models add, as layer options: `keep_it_steady(center=False)` (`RMSNorm`),
  `pay_attention(share_labels=, spins=, spin_speed=, biases=)` (GQA, RoPE),
  `thinking_block(middle=, gated=, center=, biases=)` (SwiGLU), and `sb.swish` (`silu`).
- Writing with a brain that spins keeps the labels and contents already read (KV cache).
- Choppers can start from bytes, with special pieces (GPT-2 style byte-level BPE).
- `surprise` ignores answers of `-1` ("nothing to guess").

### Changed

- `sb.what_can_i_afford()` now says the graphics card is not used because smolbrain
  computes with the processor (it said "not used yet (chapter 14)").

### Fixed

- Pixels are scaled the same way on every machine (the CI failed on macOS), test paths
  work on Windows, and the NumPy backend type-checks with NumPy 2.5.

- Chapter 11, "Brains that write": `sb.Blabber(name, size="tiny" | "small" | "medium",
  context=64, chopper=None)` (also `GPT`), a small decoder-only transformer built from
  smolbrain's layers. `bro.here_is_stuff(text)` cuts a text into windows of `context`
  pieces; `be_wrong_less(text, check_with=)`; `how_wrong(text)`;
  `make_stuff_up(prompt, max_pieces=, weirdness=, stop_at=, live=)` (also `generate`,
  with `max_tokens`, `temperature`, `stop`, `stream`); `guess(text)` and
  `how_sure(text, count=5)` for the next piece; `chop`, `unchop`, `count_pieces`.
  Blabbers are kept in `.smol` files with their chopper.
- `sb.make_chopper(text, pieces=None)` (also `train_tokenizer`): one piece per letter,
  or byte-pair encoding up to `pieces`, glued inside words only. `Chopper.chop`
  (`tokenize`), `numbers` (`encode`), `unchop` (`detokenize`, `decode`), `count_pieces`
  (`count_tokens`).
- `sb.Text` and `sb.from_text(file)` (also `TextDataset`): a whole text; `sb.split`
  keeps its end for later, without shuffling; `sb.peek` shows its first lines.
  `sb.datasets.shakespeare()` (TinyShakespeare, 1.1 MB).
- `only_looks_back=True` on `sb.pay_attention` and `sb.thinking_block`: causal attention.
- `sb.next_word(pieces)`: answers the next piece of text after every piece.
- `surprise` takes scores of shape `(examples, words, choices)` with answers
  `(examples, words)`.
- `sb.neurons` works on each word of `(examples, words, numbers)` blocks.
- Faster `**` (`Backend.power`) and faster `@` of a block of words by a table.
- `.smol` recipes name the kind of brain, so other kinds can be opened again.
- Chapter 10, "Paying attention": layers for sentences, shape `(examples, words,
  numbers per word)`. `sb.word_to_numbers(size)` (also `Embedding`), `sb.mash()` (also
  `GlobalAveragePooling1D`), `sb.remembers_order(size, kind="gru" | "simple",
  every_step=False)` (also `GRU`, `RNN`), `sb.pay_attention(heads)` (also
  `MultiHeadAttention`), `sb.position_tag()` (also `PositionalEmbedding`),
  `sb.keep_it_steady()` (also `LayerNorm`), `sb.shortcut(*layers)` (also `Residual`) and
  `sb.thinking_block(heads, wider=4)` (also `TransformerBlock`), a pre-norm block.
- `sb.from_sentences(sentences, answers, length=)` (also `TextVectorization`): a
  vocabulary, one number per word, `""` to pad and `"?"` for unknown words;
  `Dataset.vocabulary`; `sb.sentences(length, vocabulary)`; `peek` shows sentences;
  `bro.guess("the cat saw the dog")` reads plain text; `.smol` files keep the vocabulary.
- `sb.datasets.who_did_it(count, chatter=)`: sentences about two animals, made up by
  smolbrain, where only word order tells who did it.
- `bro.who_looks_at_whom(sentence, layer=, head=)` (also `attention_map`): the
  attention shares, as a table in percent.
- `@` on blocks of 3 dimensions or more, with broadcasting; `x[index]` with its blame
  (repeated picks add up); `sb.stack(blocks, axis)`; `Backend.put_back()` and `stack()`.
- `TooMuchChoppingWarning` when a sentence is longer than the brain reads.
- Chapter 9, "Doing more with less": `bro.budget(data, bite_size=)` (also
  `estimate_memory`) counts the memory learning will take before it starts (numbers,
  blame, the steps' memory, one step, one bite, the data) and says if it fits;
  `sb.what_can_i_afford()` (also `system_info`) gives the memory, free memory and cores.
- `bro.pretend_bigger_bites(4)` (also `gradient_accumulation`), and
  `pretend_bigger_bites=` in `sb.be_wrong_less`: one step every 4 bites, their blame
  added up.
- `bro.squeeze(16 / 8)` (also `quantize`): float16, or int8 with one scale per neuron
  (symmetric). Squeezed brains answer but refuse to learn, are kept squeezed in `.smol`
  files, and `weigh()` / `show_me_inside()` say so. `bro.fit_in("150KB")` squeezes just
  enough, or raises `TooBigError`.
- `Backend.as_kind()`.

- Chapter 8, "Seeing things": `sb.pattern_finder(count, size=3, step=1, keep_size=False)`
  (also `Conv2d` / `Conv2D`), a convolution that gives one map per pattern, and
  `sb.shrink(size=2)` (also `MaxPool2d` / `MaxPooling2D`), max pooling. Images are
  channels-last: `(examples, height, width)` or `(examples, height, width, colors)`.
- `sb.mess_with_it(shift=2, rotate=10, zoom=0.1, flip=False)` (also `augment`,
  `RandomAugment`): a layer that moves, turns, zooms and flips images at random while
  learning only; `.on(data)` messes with a copy of a dataset once, to test a brain.
- `sb.from_folder(folder, size=, colors=)` (also `ImageFolder`): one subfolder per answer.
  PNG files are read by smolbrain itself (zlib, every filter, palettes, 1 to 16 bits);
  other kinds use Pillow if it's installed. `sb.to_folder(data, folder)` (also
  `save_images`) writes a dataset as PNG files.
- `bro.what_it_sees(image, layer=)` (also `feature_maps`): draws the maps of a pattern
  finder with characters.
- `Numbers.windows(size, step, pad)` (also `unfold`), with its backward rule;
  `Backend.windows()`, `add_windows()` and `pick_pixels()`.
- `.smol` recipes know `pattern_finder`, `shrink` and `mess_with_it`; `show_me_inside`
  gives the shape of every map.

- Chapter 7, "Keeping a brain around": `bro.keep(file)` (also `save`) and `sb.open(file)`
  (also `sb.load`) write and read `.smol` files: safetensors files, with the brain's recipe
  (layers, answers, settings, history, diary) and a SHA-256 fingerprint in the metadata.
  Opening one never runs code. Writes go to a draft file first, then replace the old one.
- `bro.weigh()` (also `size`): how many numbers, in memory and on disk.
- `sb.keep_numbers(layer, file)` / `sb.open_numbers(layer, file)` (also `save_weights` /
  `load_weights`) for layers you wrote yourself; `Layer.what_it_knows()` (also
  `state_dict`) and `Layer.remember()` (also `load_state_dict`).
- `BadFileError` (not a `.smol` file, damaged, or made by a newer smolbrain) and
  `NotKeptWarning` (your own judge or steps can't go in a file).
- `Backend.read_bytes()` and `to_bytes()`.
- `why()` now describes the whole training history, not only the last `be_wrong_less`;
  `Neurons.inputs` is read from the weights' shape.

- Chapter 6, "Did it really learn?": `bro.prove_it(data)` (also `evaluate`, compares with
  a lazy brain that always gives the most common answer), `bro.how_sure(x)` (also
  `predict_proba`), `bro.where_it_fails(data)` (also `confusion_matrix`),
  `bro.worst_guesses(data, n)` (also `top_errors`, returns a dataset),
  `bro.what_it_looks_at(example)` (also `saliency_map`), `bro.show_progress()` (also
  `plot_history`, a chart in characters, or matplotlib with `picture=True`), `bro.why()`
  (also `explain`, every decision the brain made by itself), and `bro.predict`.
- `be_wrong_less(..., check_with=data)`: a loss on data the brain doesn't learn from, after
  each round, in `history.check_losses`; `stop_when_bored` watches it.
- `MemorizedItWarning` from `prove_it`, when the brain is 10 points better on what it
  learned from than on new examples.
- `smolbrain.observe`: `Proof`, `HowSure`, `Confusion`, `Diary`, `progress_chart`,
  `progress_picture`, `blame_map`, `what_mattered`, `draw_blame`.
- `Dataset.example(i)`, one example ready for `guess`; `sb.peek`'s drawing helpers are
  public (`draw_image`, `side_by_side`).
- Chapter 5, "What the brain learns from": `sb.Dataset`, `sb.from_lists`, `sb.from_csv`
  (also `read_csv`), `sb.split`, `sb.shuffle`, `sb.peek` (also `head`, draws images with
  characters), `Dataset.right_answers()`, and `bro.here_is_stuff(data)`.
- Built-in datasets: `sb.datasets.flowers()` (bundled), `houses()`, `digits()` and
  `clothes()` (downloaded once to `~/.cache/smolbrain` or `$SMOLBRAIN_HOME`, checked by
  SHA-256).
- `sb.make_it_fair()` (also `Normalization`): a layer that learns the scale of each column
  from the training data, with `fill_missing=True`. `Layer.get_to_know()` (also `adapt`).
- `bro.be_wrong_less()` takes a dataset, or uses `here_is_stuff`; above 1,000 examples it
  learns in bites of 32. Missing values are explained (`BadDataError`).
- `Backend.from_bytes()`, `where()` and `is_missing()`.
- Chapter 4, "Building a brain": `sb.Brain` (also `Model`) with `looks_at` (`sb.columns`,
  `sb.image`), `thinks_with`, `answers` (`sb.one_of`, `sb.yes_or_no`, `sb.some_of`,
  `sb.a_number`, with named choices), `forget_on_purpose`, `show_me_inside`, `guess`,
  `be_wrong_less`, `how_wrong`, `history`, and the settings `learns_like`, `judged_by`,
  `calm_down`, `slow_down_over_time`, `stop_when_bored`.
- `sb.Brain` shortcuts: `looks_at(8)` / `looks_at((28, 28))`, `thinks_with(16, 16)`,
  `answers("cat", "dog")`. Without `looks_at` or `answers`, the brain guesses them from the
  data on its first `be_wrong_less`, and prints what it guessed (it refuses to guess when
  whole numbers 0, 1, 2... could be choices or amounts).
- `sb.forget_on_purpose` (also `Dropout`), active only inside `learning_mode()`.
- `WrongThingError` (and `ErreurMauvaiseChose`), for the wrong kind of thing.
- `Backend.chance()`: random numbers between 0 and 1.
- Chapter 3, "Being wrong less": `sb.be_wrong_less` (also `train`) with `times`, `judged_by`,
  `learns_like`, `step`, `carefully`, `bite_size`, `calm_down`, `slow_down_over_time`,
  `stop_when_bored` and `quiet`; it returns a `History`. `sb.how_wrong` (also `compute_loss`).
- Judges: `squared_error` (`mse`), `surprise` (`cross_entropy`), `yes_no_surprise`
  (`binary_cross_entropy`).
- Optimizers: `SmartSteps` (`Adam`, AdamW with `shrink_weights`), `PlainSteps` (`SGD`, with
  momentum). `calm_down` (`clip_gradients`) and a cosine step schedule.
- `GaveUpError` when the loss explodes, `NotLearningWarning` when it doesn't move.
- Chapter 2, "Neurons and layers": `sb.Layer` (`think`, `learnable`, `forget_blame`),
  `sb.neurons` (also `Dense` / `Linear`), `sb.flatten`, and the activations
  `ignore_negatives`, `smooth_ignore_negatives`, `squash01`, `squash_both_ways`,
  `into_percentages` (also `relu`, `gelu`, `sigmoid`, `tanh`, `softmax`).
- `Numbers`: comparisons, `tanh()`, `max()`.
- `sb.same_luck` (also `seed`), for repeatable random numbers.
- Chapter 1, "Your brain is just numbers": `Numbers` (tensors), `sb.numbers`, `sb.zeros`,
  `sb.ones`, `sb.random`, arithmetic with broadcasting, `@`, `sum`, `mean`, `reshape`,
  `flatten`, `transpose`, `exp`, `log`, and autograd (`find_who_to_blame`, `no_blame`),
  with serious aliases (`tensor`, `backward`, `grad`, `no_grad`, ...).
- `NothingToBlameError` (and `ErreurRienABlamer`).
- The NumPy backend, behind the `Backend` protocol.
- The book: a VitePress site in `docs/`, in English and French, with chapter 1.

- Project skeleton: `src` layout, layered architecture checked by import-linter.
- Errors and warnings that teach (`smolbrain.errors`), with French twins (`smolbrain.fr`).
- Dictionaries (EN/FR), architecture notes, first ADRs, roadmap.
- Logo: the pixel brain and the `smo\Bra!n` wordmark (`docs/public/`).

### Fixed

- Backward rules receive their result (`backward(out)`) instead of holding it in a
  closure: no more reference cycles, so a finished calculation is freed at once. Learning
  the seeing digits brain went from about 1 GB to under 100 MB.
- Checking for missing values no longer copies the data (one sum first, then rows).
- Blame is no longer copied when it is already the right kind.
