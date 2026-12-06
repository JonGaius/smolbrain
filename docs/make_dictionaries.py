"""Writes docs/reference/dictionary.md and docs/fr/reference/dictionnaire.md.

One list of entries, a definition in each language. Every name is checked
against the code: an entry for something that doesn't exist stops everything.
The French names come from ``smolbrain/fr/names.py``.

    make dictionaries
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import smolbrain as sb
import smolbrain.fr as fr
from smolbrain.fr import names

ROOT = Path(__file__).parent

CHAPTERS = {
    1: ("01-numbers", "01-nombres"),
    2: ("02-neurons", "02-neurones"),
    3: ("03-being-wrong-less", "03-se-tromper-moins"),
    4: ("04-building-a-brain", "04-construire-un-cerveau"),
    5: ("05-data", "05-donnees"),
    6: ("06-did-it-really-learn", "06-a-t-il-vraiment-appris"),
    7: ("07-keeping-a-brain", "07-garder-un-cerveau"),
    8: ("08-seeing-things", "08-voir-des-choses"),
    9: ("09-doing-more-with-less", "09-faire-plus-avec-moins"),
    10: ("10-paying-attention", "10-faire-attention"),
    11: ("11-brains-that-write", "11-des-cerveaux-qui-ecrivent"),
    12: ("12-learning-a-bit-more", "12-apprendre-encore-un-peu"),
    13: ("13-in-french", "13-en-francais"),
    14: ("14-faster", "14-plus-vite"),
    15: ("15-copying-itself", "15-se-recopier"),
    16: ("16-who-knows-whom", "16-qui-connait-qui"),
    17: ("17-making-things-up", "17-inventer"),
}

# where each kind of name lives, to check it exists
OWNERS = {
    "sb": sb,
    "datasets": sb.datasets,
    "brain": sb.Brain,
    "llm": sb.Blabber,
    "numbers": sb.Numbers,
    "layer": sb.Layer,
    "data": sb.Dataset,
    "history": sb.History,
}
# set on each object when it's made, so not on the class
INSTANCE = {("numbers", "blame"), ("numbers", "data"), ("brain", "layers"), ("brain", "history"), ("data", "vocabulary")}

KINDS = {
    "function": ("function", "fonction"),
    "class": ("class", "classe"),
    "layer": ("layer", "couche"),
    "answer": ("kind of answer", "sorte de réponse"),
    "activation": ("activation", "activation"),
    "judge": ("judge", "juge"),
    "dataset": ("built-in data", "données fournies"),
    "brain": ("brain method", "méthode d'un cerveau"),
    "llm": ("language model method", "méthode d'un modèle de langage"),
    "numbers": ("numbers method", "méthode des nombres"),
    "layer method": ("layer method", "méthode d'une couche"),
    "data": ("data method", "méthode des données"),
    "property": ("property", "propriété"),
    "setting": ("setting", "réglage"),
    "error": ("error", "erreur"),
    "warning": ("warning", "avertissement"),
}

# (owner, name, kind, serious names, chapter, example, English, French)
E = [
    # ---- numbers and blame
    ("sb", "numbers", "function", "tensor", 1, "sb.numbers([[1, 2], [3, 4]])",
     "Makes a table of numbers (a tensor).",
     "Fabrique un tableau de nombres (un tenseur)."),
    ("sb", "zeros", "function", "zeros", 1, "sb.zeros(3, 4)",
     "A table full of 0. `sb.ones` fills it with 1.",
     "Un tableau rempli de 0. `sb.uns` le remplit de 1."),
    ("sb", "ones", "function", "ones", 1, "sb.ones(3, 4)",
     "A table full of 1.",
     "Un tableau rempli de 1."),
    ("sb", "random", "function", "randn", 1, "sb.random(3, 4)",
     "A table of random numbers, around 0.",
     "Un tableau de nombres au hasard, autour de 0."),
    ("sb", "stack", "function", "torch.stack", 10, "sb.stack([a, b], axis=1)",
     "Piles tables of the same shape along a new dimension.",
     "Empile des tableaux de même forme le long d'une nouvelle dimension."),
    ("numbers", "shape", "property", "shape", 1, "x.shape",
     "The shape of the table: `(3, 4)` is 3 rows of 4.",
     "La forme du tableau : `(3, 4)`, c'est 3 lignes de 4."),
    ("numbers", "size", "property", "numel()", 1, "x.size",
     "How many numbers the table holds.",
     "Combien de nombres contient le tableau."),
    ("numbers", "dtype", "property", "dtype", 1, "x.dtype",
     "The kind of numbers: `float32` unless asked otherwise.",
     "La sorte de nombres : `float32`, sauf si on demande autre chose."),
    ("numbers", "reshape", "numbers", "reshape()", 1, "x.reshape(4, 3)",
     "Changes the shape, keeps the numbers.",
     "Change la forme, garde les nombres."),
    ("numbers", "flatten", "numbers", "flatten()", 1, "x.flatten()",
     "Puts every number on one line.",
     "Met tous les nombres sur une seule ligne."),
    ("numbers", "transpose", "numbers", "transpose(), .T", 1, "x.T",
     "Rows become columns.",
     "Les lignes deviennent des colonnes."),
    ("numbers", "sum", "numbers", "sum()", 1, "x.sum(axis=0)",
     "Adds the numbers up, all of them or along one dimension.",
     "Additionne les nombres, tous ou le long d'une dimension."),
    ("numbers", "mean", "numbers", "mean()", 1, "x.mean()",
     "The average, of all the numbers or along one dimension.",
     "La moyenne, de tous les nombres ou le long d'une dimension."),
    ("numbers", "max", "numbers", "max()", 1, "x.max(axis=0)",
     "The biggest number. Only the winner gets blamed.",
     "Le plus grand nombre. Seul le gagnant reçoit le blâme."),
    ("numbers", "exp", "numbers", "exp()", 1, "x.exp()",
     "The exponential of each number. `x.log()` is the opposite.",
     "L'exponentielle de chaque nombre. `x.log()` fait le contraire."),
    ("numbers", "log", "numbers", "log()", 1, "x.log()",
     "The logarithm of each number.",
     "Le logarithme de chaque nombre."),
    ("numbers", "tanh", "numbers", "tanh()", 1, "x.tanh()",
     "Squashes each number between -1 and 1.",
     "Écrase chaque nombre entre -1 et 1."),
    ("numbers", "windows", "numbers", "unfold()", 8, "x.windows(3, step=1, pad=0)",
     "Every 3 x 3 square of a batch of images. A pixel in several squares is blamed by each of them.",
     "Tous les carrés de 3 x 3 d'un lot d'images. Un pixel dans plusieurs carrés reçoit le blâme de chacun."),
    ("numbers", "item", "numbers", "item()", 1, "x.item()",
     "The one number inside, as a Python number.",
     "Le seul nombre du tableau, en nombre Python."),
    ("numbers", "tolist", "numbers", "tolist()", 1, "x.tolist()",
     "The numbers, as Python lists.",
     "Les nombres, en listes Python."),
    ("numbers", "find_who_to_blame", "numbers", "backward()", 3, "loss.find_who_to_blame()",
     "Works out how much of the mistake comes from each number: the gradients.",
     "Calcule quelle part de l'erreur vient de chaque nombre : les gradients."),
    ("numbers", "blame", "property", "grad", 3, "x.blame",
     "The share of the mistake that comes from `x` (its gradient).",
     "La part de l'erreur qui vient de `x` (son gradient)."),
    ("numbers", "forget_blame", "numbers", "zero_grad()", 3, "x.forget_blame()",
     "Sets the blame back to zero.",
     "Remet le blâme à zéro."),
    ("sb", "no_blame", "function", "no_grad()", 3, "with sb.no_blame():",
     "Computes without keeping track of blame: faster, less memory.",
     "Calcule sans suivre le blâme : plus rapide, moins de mémoire."),
    ("numbers", "data", "property", "data", 3, "w.data -= 0.1 * w.blame",
     "The bare numbers, to change them by hand without being blamed for it.",
     "Les nombres tout nus, pour les changer à la main sans que ça compte dans le blâme."),

    # ---- a brain
    ("sb", "Brain", "class", "Model", 4, 'sb.Brain("digits")',
     "An empty brain, with a name.",
     "Un cerveau vide, avec un nom."),
    ("brain", "looks_at", "brain", "input()", 4, "bro.looks_at(sb.image(28, 28))",
     "What the brain looks at. Left out, the brain guesses it from the data.",
     "Ce que regarde le cerveau. Si on ne le dit pas, il le devine à partir des données."),
    ("sb", "columns", "function", "input()", 4, "sb.columns(8)",
     "8 columns of numbers (a table, a CSV). `bro.looks_at(8)` says the same.",
     "8 colonnes de nombres (un tableau, un CSV). `bro.regarde(8)` dit la même chose."),
    ("sb", "image", "function", "input()", 4, "sb.image(28, 28)",
     "28 x 28 images. Add `colors=3` for colored ones. `bro.looks_at((28, 28))` says the same.",
     "Des images de 28 x 28. Avec `couleurs=3`, en couleurs. `bro.regarde((28, 28))` dit la même chose."),
    ("sb", "sentences", "function", "input()", 10, "sb.sentences(20, vocabulary)",
     "Sentences of up to 20 words, as numbers from the vocabulary.",
     "Des phrases de 20 mots au plus, en numéros du vocabulaire."),
    ("brain", "thinks_with", "brain", "layers", 4, "bro.thinks_with(sb.flatten(), 128, 64)",
     "The layers, in order. A plain number is that many neurons.",
     "Les couches, dans l'ordre. Un simple nombre, c'est autant de neurones."),
    ("brain", "answers", "brain", "output()", 4, 'bro.answers("cat", "dog")',
     "What the brain answers. Left out, the brain guesses it from the data.",
     "Ce que répond le cerveau. Si on ne le dit pas, il le devine à partir des données."),
    ("sb", "one_of", "answer", "classification", 4, 'sb.one_of("cat", "dog")',
     "One answer among several choices, with names or just a count: `sb.one_of(10)`.",
     "Une réponse parmi plusieurs choix, avec des noms ou juste un nombre : `sb.un_parmi(10)`."),
    ("sb", "yes_or_no", "answer", "binary classification", 4, "sb.yes_or_no()",
     "Yes or no.",
     "Oui ou non."),
    ("sb", "some_of", "answer", "multi-label", 4, "sb.some_of(5)",
     "Several of 5 choices at once.",
     "Plusieurs choix parmi 5 à la fois."),
    ("sb", "a_number", "answer", "regression", 4, "sb.a_number()",
     "A number, like a price.",
     "Un nombre, comme un prix."),
    ("sb", "next_word", "answer", "language modeling", 11, "sb.next_word(pieces)",
     "The next piece of text, after each piece. `sb.Blabber` sets it up itself.",
     "Le morceau de texte suivant, après chaque morceau. `sb.Bavard` le règle tout seul."),
    ("sb", "itself", "answer", "autoencoder", 15, "bro.answers(sb.itself())",
     "The example itself: the brain learns to copy it through a narrow middle.",
     "L'exemple lui-même : le cerveau apprend à le recopier à travers un passage étroit."),
    ("sb", "less_noise", "answer", "diffusion (DDPM)", 17, "bro.answers(sb.less_noise(steps=100))",
     "The clean image under some noise, in 100 levels of noise.",
     "L'image propre sous du bruit, avec 100 niveaux de bruit."),
    ("sb", "forger_and_detective", "function", "GAN", 17, "sb.forger_and_detective(forger, detective, ideas=16)",
     "A forger turns 16 random numbers into an image, a detective says \"real or fake?\". They learn against each other.",
     "Un faussaire transforme 16 nombres au hasard en image, un détective dit « vraie ou fausse ? ». Ils apprennent l'un contre l'autre."),
    ("brain", "forget_on_purpose", "brain", "dropout()", 6, "bro.forget_on_purpose(0.2)",
     "Forgets 20% of the neurons at random while learning, so the brain can't learn by heart.",
     "Oublie 20 % des neurones au hasard pendant l'apprentissage, pour que le cerveau n'apprenne pas par cœur."),
    ("brain", "show_me_inside", "brain", "summary()", 4, "bro.show_me_inside()",
     "The layers, how many numbers each one learns, and the size of the brain.",
     "Les couches, combien de nombres chacune apprend, et la taille du cerveau."),
    ("brain", "layers", "property", "layers", 4, "bro.layers[:-1]",
     "The brain's layers, as a list.",
     "Les couches du cerveau, en liste."),

    # ---- layers
    ("sb", "Layer", "class", "nn.Module", 4, "class Doubler(sb.Layer):",
     "Your own layer: write its `think(self, x)`.",
     "Ta propre couche : écris sa méthode `reflechir(self, x)`."),
    ("layer", "think", "layer method", "forward()", 4, "def think(self, x):",
     "What a layer does to what comes in. `layer(x)` calls it.",
     "Ce qu'une couche fait de ce qui entre. `couche(x)` l'appelle."),
    ("layer", "learnable", "layer method", "parameters()", 4, "layer.learnable()",
     "Every number the layer can learn, those of the layers inside it included.",
     "Tous les nombres que la couche peut apprendre, y compris ceux des couches qu'elle contient."),
    ("layer", "what_it_knows", "layer method", "state_dict()", 7, "layer.what_it_knows()",
     "Every number the layer learned, by name.",
     "Tous les nombres que la couche a appris, par nom."),
    ("layer", "remember", "layer method", "load_state_dict()", 7, "layer.remember(numbers)",
     "Puts back numbers given by `what_it_knows`.",
     "Remet des nombres donnés par `ce_qu_il_sait`."),
    ("sb", "neurons", "layer", "Dense, Linear", 2, "sb.neurons(128)",
     "128 neurons, each connected to everything that comes in. `then=` picks the activation.",
     "128 neurones, chacun relié à tout ce qui entre. `puis=` choisit l'activation."),
    ("sb", "pattern_finder", "layer", "Conv2d", 8, "sb.pattern_finder(32, size=3)",
     "Looks for 32 patterns of 3 x 3 pixels everywhere in an image, and gives one map per pattern. `keep_size=True` keeps the size of the image, `step=2` halves it.",
     "Cherche 32 motifs de 3 x 3 pixels partout dans une image, et donne une carte par motif. `garder_la_taille=True` garde la taille de l'image, `pas=2` la divise par 2."),
    ("sb", "shrink", "layer", "MaxPool2d", 8, "sb.shrink(2)",
     "Keeps the biggest number of each 2 x 2 square: the image is half as wide and half as high.",
     "Garde le plus grand nombre de chaque carré de 2 x 2 : l'image devient 2 fois plus petite dans chaque sens."),
    ("sb", "unshrink", "layer", "Upsample", 15, "sb.unshrink(2)",
     "The opposite of `shrink`: each pixel becomes a 2 x 2 square.",
     "Le contraire de `retrecir` : chaque pixel devient un carré de 2 x 2."),
    ("sb", "flatten", "layer", "Flatten", 4, "sb.flatten()",
     "Turns an image into one line of numbers.",
     "Transforme une image en une ligne de nombres."),
    ("sb", "make_it_fair", "layer", "Normalization", 5, "sb.make_it_fair(fill_missing=True)",
     "First layer: puts every column on the same scale, learned on the training data. `fill_missing=True` fills the holes with the column's average.",
     "Première couche : met toutes les colonnes à la même échelle, apprise sur les données d'entraînement. `remplir_les_trous=True` bouche les trous avec la moyenne de la colonne."),
    ("sb", "mess_with_it", "layer", "RandomAugment", 8, "sb.mess_with_it(shift=2, rotate=10, zoom=0.1)",
     "First layer: while learning, moves, turns and zooms each image a little, at random. `.on(data)` makes a messed-up copy of some data, once.",
     "Première couche : pendant l'apprentissage, déplace, tourne et zoome chaque image un peu, au hasard. `.on(donnees)` fait une fois une copie abîmée de données."),
    ("sb", "word_to_numbers", "layer", "Embedding", 10, "sb.word_to_numbers(64)",
     "Gives each word a list of 64 numbers, learned.",
     "Donne à chaque mot une liste de 64 nombres, apprise."),
    ("sb", "mash", "layer", "GlobalAveragePooling1D", 10, "sb.mash()",
     "The average of the words of a sentence: one list of numbers. The order is lost.",
     "La moyenne des mots d'une phrase : une seule liste de nombres. L'ordre est perdu."),
    ("sb", "remembers_order", "layer", "GRU, RNN", 10, "sb.remembers_order(64)",
     "Reads a sentence in order, one word at a time, and keeps a 64-number summary. `kind=\"simple\"` has no gates, `every_step=True` gives the memory after each word.",
     "Lit une phrase dans l'ordre, un mot à la fois, et garde un résumé de 64 nombres. `sorte=\"simple\"` n'a pas de portes, `a_chaque_pas=True` donne la mémoire après chaque mot."),
    ("sb", "pay_attention", "layer", "MultiHeadAttention", 10, "sb.pay_attention(heads=4)",
     "Each word asks a question, compares it with every word's label, and takes their contents. `only_looks_back=True` for a brain that writes, `share_labels=3` for GQA, `spins=True` for RoPE.",
     "Chaque mot pose une question, la compare avec l'étiquette de chaque mot, et prend leurs contenus. `regarde_seulement_avant=True` pour un cerveau qui écrit, `partager_etiquettes=3` pour GQA, `tourne=True` pour RoPE."),
    ("sb", "position_tag", "layer", "PositionalEmbedding", 10, "sb.position_tag()",
     "Adds to each word a learned list of numbers for its place. Without it, attention doesn't see the order.",
     "Ajoute à chaque mot une liste de nombres apprise pour sa place. Sans elle, l'attention ne voit pas l'ordre."),
    ("sb", "keep_it_steady", "layer", "LayerNorm, RMSNorm", 10, "sb.keep_it_steady()",
     "Gives each word's numbers an average of 0 and a spread of 1. `center=False` only divides by their size (RMSNorm).",
     "Donne aux nombres de chaque mot une moyenne de 0 et un écart de 1. `centrer=False` divise seulement par leur taille (RMSNorm)."),
    ("sb", "shortcut", "layer", "Residual", 10, "sb.shortcut(*layers)",
     "Adds what comes in to what its layers give. Helps deep brains learn.",
     "Ajoute ce qui entre à ce que donnent ses couches. Aide les cerveaux profonds à apprendre."),
    ("sb", "thinking_block", "layer", "TransformerBlock", 10, "sb.thinking_block(heads=4)",
     "A transformer block: attention, then neurons on each word, with `keep_it_steady` and shortcuts. `gated=True` for SwiGLU.",
     "Un bloc de transformer : l'attention, puis des neurones sur chaque mot, avec `garder_stable` et des raccourcis. `avec_porte=True` pour SwiGLU."),
    ("sb", "fuzzy_middle", "layer", "Reparameterize (VAE)", 15, "sb.fuzzy_middle(8)",
     "The middle of an autoencoder: 8 slightly blurred numbers, so new ones can be made up.",
     "Le milieu d'un autoencodeur : 8 nombres un peu flous, pour pouvoir en inventer de nouveaux."),
    ("sb", "ask_the_neighbors", "layer", "GCNConv", 16, "sb.ask_the_neighbors(64)",
     "Each point of a graph averages itself and its neighbors, then 64 neurons think.",
     "Chaque point d'un graphe fait la moyenne de lui-même et de ses voisins, puis 64 neurones réfléchissent."),

    # ---- activations
    ("sb", "ignore_negatives", "activation", "relu", 2, "sb.neurons(128, then=sb.ignore_negatives)",
     "Replaces negative numbers with 0. That's all. The default.",
     "Remplace les nombres négatifs par 0. C'est tout. Celle par défaut."),
    ("sb", "smooth_ignore_negatives", "activation", "gelu", 10, "sb.smooth_ignore_negatives",
     "The same, gently.",
     "Pareil, en douceur."),
    ("sb", "swish", "activation", "silu", 12, "sb.swish",
     "Each number times `squash01` of itself.",
     "Chaque nombre fois `ecraser01` de lui-même."),
    ("sb", "squash01", "activation", "sigmoid", 2, "sb.squash01",
     "Squashes everything between 0 and 1.",
     "Écrase tout entre 0 et 1."),
    ("sb", "squash_both_ways", "activation", "tanh", 2, "sb.squash_both_ways",
     "Squashes everything between -1 and 1.",
     "Écrase tout entre -1 et 1."),
    ("sb", "into_percentages", "activation", "softmax", 2, "sb.into_percentages",
     "Turns scores into percentages that add up to 100%.",
     "Transforme des scores en pourcentages qui font 100 %."),

    # ---- data
    ("sb", "Dataset", "class", "Dataset", 5, "sb.Dataset",
     "Examples and their answers.",
     "Des exemples et leurs réponses."),
    ("sb", "from_lists", "function", "TensorDataset", 5, "sb.from_lists(inputs, answers)",
     "Data already in memory. Answers that are names become choices, in alphabetical order.",
     "Des données déjà en mémoire. Des réponses qui sont des noms deviennent des choix, par ordre alphabétique."),
    ("sb", "from_csv", "function", "read_csv()", 5, 'sb.from_csv("houses.csv", answer="price")',
     "A table from a CSV file, with the column to guess.",
     "Un tableau depuis un fichier CSV, avec la colonne à deviner."),
    ("sb", "from_folder", "function", "ImageFolder", 8, 'sb.from_folder("pets/", size=(64, 64))',
     "Images from a folder: the name of each subfolder is the answer.",
     "Des images depuis un dossier : le nom de chaque sous-dossier est la réponse."),
    ("sb", "to_folder", "function", "save_images()", 8, 'sb.to_folder(data, "some_digits/")',
     "Writes the images as PNG files, one folder per answer.",
     "Écrit les images en fichiers PNG, un dossier par réponse."),
    ("sb", "from_sentences", "function", "TextVectorization", 10, "sb.from_sentences(sentences, answers)",
     "Sentences: each word becomes its number in the vocabulary.",
     "Des phrases : chaque mot devient son numéro dans le vocabulaire."),
    ("sb", "from_text", "function", "TextDataset", 11, 'sb.from_text("book.txt")',
     "A whole text, from a file.",
     "Un texte entier, depuis un fichier."),
    ("sb", "from_graph", "function", "Data (PyG)", 16, "sb.from_graph(points, links, answers)",
     "A graph: points with their numbers, and who is linked to whom. `None` for unknown answers.",
     "Un graphe : des points avec leurs nombres, et qui est relié à qui. `None` pour les réponses inconnues."),
    ("sb", "split", "function", "train_test_split()", 5, "sb.split(data, keep_for_later=0.2)",
     "Keeps 20% of the data aside, to test later. On a text, keeps the end.",
     "Met 20 % des données de côté, pour tester plus tard. Sur un texte, garde la fin."),
    ("sb", "shuffle", "function", "shuffle()", 5, "sb.shuffle(data)",
     "Mixes the examples up.",
     "Mélange les exemples."),
    ("sb", "peek", "function", "head()", 5, "sb.peek(data, 5)",
     "Shows 5 examples. Images are drawn with letters.",
     "Montre 5 exemples. Les images sont dessinées avec des caractères."),
    ("data", "right_answers", "data", "y", 5, "data.right_answers()",
     "The right answers, in the same words as `bro.guess()`.",
     "Les bonnes réponses, avec les mêmes mots que `bro.deviner()`."),
    ("data", "example", "data", "dataset[i]", 6, "data.example(3)",
     "One example, by its number.",
     "Un seul exemple, par son numéro."),
    ("data", "pick", "data", "Subset", 5, "data.pick(range(1000))",
     "Some of the examples, by their numbers.",
     "Une partie des exemples, par leurs numéros."),
    ("data", "vocabulary", "property", "vocab", 10, "data.vocabulary",
     "Every word, in the order of their numbers. `\"\"` fills short sentences, `\"?\"` stands for unknown words.",
     "Tous les mots, dans l'ordre de leurs numéros. `\"\"` complète les phrases courtes, `\"?\"` remplace les mots inconnus."),
    ("brain", "here_is_stuff", "brain", "fit(data)", 5, "bro.here_is_stuff(learning)",
     "The data to learn from.",
     "Les données dont le cerveau apprend."),

    # ---- built-in data
    ("datasets", "digits", "dataset", "MNIST", 5, "sb.datasets.digits()",
     "70,000 handwritten digits.",
     "70 000 chiffres écrits à la main."),
    ("datasets", "clothes", "dataset", "FashionMNIST", 5, "sb.datasets.clothes()",
     "70,000 small pictures of clothes.",
     "70 000 petites images de vêtements."),
    ("datasets", "flowers", "dataset", "Iris", 5, "sb.datasets.flowers()",
     "150 measured flowers, the classic.",
     "150 fleurs mesurées, le classique."),
    ("datasets", "houses", "dataset", "California Housing", 5, "sb.datasets.houses()",
     "House prices, to guess a number.",
     "Des prix de maisons, pour deviner un nombre."),
    ("datasets", "who_did_it", "dataset", "", 10, "sb.datasets.who_did_it()",
     "10,000 small sentences about two animals: which one did it? Only the order of the words says.",
     "10 000 petites phrases sur deux animaux : lequel l'a fait ? Seul l'ordre des mots le dit."),
    ("datasets", "shakespeare", "dataset", "TinyShakespeare", 11, "sb.datasets.shakespeare()",
     "Shakespeare's plays, 1.1 million characters.",
     "Les pièces de Shakespeare, 1,1 million de caractères."),
    ("datasets", "moliere", "dataset", "", 13, "sb.datasets.moliere()",
     "23 plays by Molière, in French, 1.4 million characters.",
     "23 pièces de Molière, 1,4 million de caractères."),
    ("datasets", "school", "dataset", "", 16, "sb.datasets.school()",
     "A graph: 400 pupils, their tastes, their friendships, and their club among 4.",
     "Un graphe : 400 élèves, leurs goûts, leurs amitiés, et leur club parmi 4."),

    # ---- learning
    ("brain", "be_wrong_less", "brain", "train(), fit()", 4, "bro.be_wrong_less(times=5)",
     "Learns: goes through the data 5 times, and is a little less wrong each time. `carefully=True` takes smaller steps, `step=0.001` gives the exact size, `bite_size=32` the batch size, `check_with=later` measures on other data after each round.",
     "Apprend : parcourt les données 5 fois, et se trompe un peu moins à chaque fois. `prudemment=True` fait de plus petits pas, `pas=0.001` en donne la taille exacte, `taille_des_bouchees=32` la taille des lots, `verifier_avec=plus_tard` mesure sur d'autres données après chaque tour."),
    ("sb", "be_wrong_less", "function", "train()", 3, "sb.be_wrong_less(bro, inputs, answers, times=100)",
     "The same, as a function.",
     "Pareil, en fonction."),
    ("brain", "how_wrong", "brain", "loss()", 4, "bro.how_wrong(inputs, answers)",
     "How wrong the brain is, as one number.",
     "À quel point le cerveau se trompe, en un nombre."),
    ("brain", "learns_like", "brain", "optimizer=", 4, 'bro.learns_like("sgd")',
     "How the brain takes its steps: `\"adam\"` (the default), `\"sgd\"`, `\"adamw\"`.",
     "Comment le cerveau fait ses pas : `\"adam\"` (par défaut), `\"sgd\"`, `\"adamw\"`."),
    ("sb", "SmartSteps", "class", "Adam", 3, "sb.SmartSteps",
     "Steps that adapt to each number. The default.",
     "Des pas qui s'adaptent à chaque nombre. Ceux par défaut."),
    ("sb", "PlainSteps", "class", "SGD", 3, "sb.PlainSteps",
     "Plain steps, always the same size.",
     "Des pas simples, toujours de la même taille."),
    ("brain", "judged_by", "brain", "loss=", 4, 'bro.judged_by("surprise")',
     "How mistakes are measured. Left out, the brain picks the judge that fits its answers.",
     "Comment on mesure l'erreur. Si on ne le dit pas, le cerveau prend le juge qui va avec ses réponses."),
    ("sb", "squared_error", "judge", "mse", 3, "sb.squared_error",
     "The gap between the guess and the answer, squared. For numbers.",
     "L'écart entre la réponse devinée et la bonne, au carré. Pour les nombres."),
    ("sb", "surprise", "judge", "cross_entropy", 3, "sb.surprise",
     "How surprised the brain is by the right answer. For choices.",
     "À quel point le cerveau est surpris par la bonne réponse. Pour les choix."),
    ("sb", "yes_no_surprise", "judge", "binary_cross_entropy", 3, "sb.yes_no_surprise",
     "The same, for yes or no.",
     "Pareil, pour oui ou non."),
    ("brain", "slow_down_over_time", "brain", "lr_scheduler", 4, "bro.slow_down_over_time()",
     "Smaller and smaller steps as learning goes on.",
     "Des pas de plus en plus petits au fil de l'apprentissage."),
    ("brain", "calm_down", "brain", "clip_gradients()", 4, "bro.calm_down()",
     "Keeps the brain from overreacting to one mistake.",
     "Empêche le cerveau de sur-réagir à une erreur."),
    ("brain", "stop_when_bored", "brain", "early_stopping()", 4, "bro.stop_when_bored(patience=3)",
     "Stops when it hasn't got better for 3 rounds.",
     "Arrête quand il ne s'est pas amélioré depuis 3 tours."),
    ("sb", "same_luck", "function", "seed()", 3, "sb.same_luck(42)",
     "The same luck every time: the same results.",
     "La même chance à chaque fois : les mêmes résultats."),
    ("brain", "history", "property", "history", 4, "bro.history.last",
     "How wrong it was after each round: `rounds`, `first`, `last`, `best`.",
     "À quel point il s'est trompé après chaque tour : `tours`, `premier`, `dernier`, `meilleur`."),

    # ---- resources
    ("brain", "budget", "brain", "estimate_memory()", 9, "bro.budget(data, bite_size=32)",
     "The memory needed, line by line, **before** anything runs, and whether it fits in the free memory.",
     "La mémoire nécessaire, ligne par ligne, **avant** de lancer quoi que ce soit, et si elle tient dans la mémoire libre."),
    ("brain", "pretend_bigger_bites", "brain", "gradient_accumulation()", 9, "bro.pretend_bigger_bites(4)",
     "One step every 4 batches: the steps of a 4 times bigger batch, the memory of a small one.",
     "Un pas tous les 4 lots : les pas d'un lot 4 fois plus gros, la mémoire d'un petit."),
    ("brain", "squeeze", "brain", "quantize()", 9, "bro.squeeze(8)",
     "Stores each number in 16, 8 or 4 bits: 2, 4 or about 7 times smaller. It still answers, but no longer learns.",
     "Range chaque nombre en 16, 8 ou 4 bits : 2, 4 ou environ 7 fois plus petit. Il répond toujours, mais n'apprend plus."),
    ("brain", "fit_in", "brain", "", 9, 'bro.fit_in("150KB")',
     "Squeezes just enough to fit in this much memory.",
     "Serre juste assez pour tenir dans cette mémoire."),
    ("brain", "weigh", "brain", "size()", 7, "bro.weigh()",
     "The size of the brain, in memory and on disk.",
     "La taille du cerveau, en mémoire et sur le disque."),

    # ---- the machine
    ("sb", "what_can_i_afford", "function", "system_info()", 9, "sb.what_can_i_afford()",
     "The memory (total and free), the cores and the system.",
     "La mémoire (totale et libre), les cœurs et le système."),
    ("sb", "run_on", "function", "set_backend()", 14, 'sb.run_on("gpu")',
     "Picks what computes: `\"native\"` (NumPy and a little C), `\"numpy\"`, or `\"gpu\"` (an NVIDIA graphics card, through CuPy). `\"auto\"` picks for you.",
     "Choisit ce qui calcule : `\"native\"` (NumPy et un peu de C), `\"numpy\"`, ou `\"gpu\"` (une carte graphique NVIDIA, avec CuPy). `\"auto\"` choisit pour toi."),
    ("sb", "engine", "function", "", 14, "sb.engine()",
     "The name of what computes right now.",
     "Le nom de ce qui calcule en ce moment."),

    # ---- checking
    ("brain", "prove_it", "brain", "evaluate()", 6, "bro.prove_it(later)",
     "The score on data it never learned from, next to the score of a brain that always gives the most common answer.",
     "Le score sur des données dont il n'a jamais appris, à côté de celui d'un cerveau qui donne toujours la réponse la plus courante."),
    ("brain", "guess", "brain", "predict()", 4, "bro.guess(x)",
     "Its answer. A brain always guesses.",
     "Sa réponse. Un cerveau devine, toujours."),
    ("brain", "how_sure", "brain", "predict_proba()", 6, "bro.how_sure(x)",
     "How sure it is of each answer, in %.",
     "À quel point il est sûr de chaque réponse, en %."),
    ("brain", "show_progress", "brain", "plot_history()", 6, "bro.show_progress()",
     "Draws how wrong it was, round after round.",
     "Dessine à quel point il s'est trompé, tour après tour."),
    ("brain", "where_it_fails", "brain", "confusion_matrix()", 6, "bro.where_it_fails(later)",
     "What it mixes up: the 4s taken for 9s.",
     "Ce qu'il confond : les 4 pris pour des 9."),
    ("brain", "worst_guesses", "brain", "top_errors()", 6, "bro.worst_guesses(later, 10)",
     "The 10 examples it got most wrong.",
     "Les 10 exemples où il s'est le plus trompé."),
    ("brain", "what_it_looks_at", "brain", "saliency_map()", 6, "bro.what_it_looks_at(image)",
     "Which parts of an image counted.",
     "Quelles parties d'une image ont compté."),
    ("brain", "what_it_sees", "brain", "feature_maps()", 8, "bro.what_it_sees(image)",
     "Draws the maps of a `pattern_finder`: where it found each pattern.",
     "Dessine les cartes d'un `chercheur_de_motifs` : où il a trouvé chaque motif."),
    ("brain", "who_looks_at_whom", "brain", "attention_map()", 10, 'bro.who_looks_at_whom("the dog was seen by the cat")',
     "How much each word looked at each word, in %.",
     "Combien chaque mot a regardé chaque mot, en %."),
    ("brain", "why", "brain", "explain()", 6, "bro.why()",
     "Explains every choice it made on its own.",
     "Explique chaque choix qu'il a fait tout seul."),
    ("brain", "copies_of", "brain", "reconstruct()", 15, "bro.copies_of(data)",
     "Its copies of the examples, as data.",
     "Ses copies des exemples, en données."),
    ("brain", "dream", "brain", "sample()", 17, "bro.dream(4, every=25)",
     "Makes up 4 new examples. For a `less_noise` brain, `every=25` shows them coming out of the noise.",
     "Invente 4 nouveaux exemples. Pour un cerveau `moins_de_bruit`, `tous_les=25` les montre sortir du bruit."),

    # ---- reusing
    ("brain", "dont_touch", "brain", "freeze()", 12, "bro.dont_touch(bro.layers[:-1])",
     "These layers stop learning. Given nothing, the whole brain.",
     "Ces couches n'apprennent plus. Si on ne donne rien, tout le cerveau."),
    ("brain", "touch_again", "brain", "unfreeze()", 12, "bro.touch_again()",
     "They learn again.",
     "Elles réapprennent."),

    # ---- language models
    ("sb", "Blabber", "class", "GPT", 11, 'sb.Blabber("bard", size="tiny")',
     "A small empty language model: `\"tiny\"`, `\"small\"` or `\"medium\"`.",
     "Un petit modèle de langage vide : `\"tiny\"`, `\"small\"` ou `\"medium\"`."),
    ("sb", "summon", "function", "from_pretrained()", 12, 'sb.summon("smollm2-135m")',
     "A language model someone else trained: SmolLM2-135M-Instruct, 135 million numbers, that can chat.",
     "Un modèle de langage entraîné par quelqu'un d'autre : SmolLM2-135M-Instruct, 135 millions de nombres, qui sait discuter."),
    ("llm", "make_stuff_up", "llm", "generate()", 11, 'llm.make_stuff_up("ROMEO:", max_pieces=200, weirdness=0.8)',
     "Writes what comes next. Literally what a language model does. `weirdness=` is the temperature, `stop_at=` stops at some text, `live=True` prints as it goes.",
     "Écrit la suite. Littéralement ce que fait un modèle de langage. `bizarrerie=` est la température, `arreter_a=` s'arrête à un texte, `en_direct=True` affiche au fur et à mesure."),
    ("llm", "talk_with", "llm", "chat(messages)", 12, 'llm.talk_with("What is the capital of France?")',
     "Answers a question, or carries on a conversation.",
     "Répond à une question, ou continue une conversation."),
    ("llm", "talk", "llm", "chat()", 12, "llm.talk()",
     "A conversation in the terminal.",
     "Une conversation dans le terminal."),
    ("llm", "act_like", "llm", "system prompt", 12, 'llm.act_like("a grumpy librarian")',
     "Gives the model a role.",
     "Donne un rôle au modèle."),
    ("llm", "remember_up_to", "llm", "context_length", 12, "llm.remember_up_to(2048)",
     "How many pieces of text it remembers.",
     "Combien de morceaux de texte il retient."),
    ("llm", "learn_a_bit_more", "llm", "finetune(), LoRA, QLoRA", 12, 'llm.learn_a_bit_more("my_notes/", fit_in="100MB")',
     "Learns a little more from a text, a folder, or (question, answer) pairs, with small changes on the side (LoRA). With `fit_in=`, on a squeezed model (QLoRA).",
     "Apprend encore un peu d'un texte, d'un dossier, ou de paires (question, réponse), avec de petits changements à côté (LoRA). Avec `tenir_dans=`, sur un modèle serré (QLoRA)."),
    ("llm", "merge_what_it_learned", "llm", "merge_lora()", 12, "llm.merge_what_it_learned()",
     "Puts the small changes into the model itself.",
     "Met les petits changements dans le modèle lui-même."),
    ("sb", "make_chopper", "function", "train_tokenizer()", 11, "sb.make_chopper(text, pieces=500)",
     "A chopper: one piece per letter, then the most common pairs glued together, up to 500 pieces (BPE).",
     "Un découpeur : un morceau par lettre, puis les paires les plus fréquentes collées, jusqu'à 500 morceaux (BPE)."),
    ("llm", "chop", "llm", "tokenize()", 11, 'llm.chop("hello world")',
     "Cuts a text into pieces (tokens).",
     "Découpe un texte en morceaux (tokens)."),
    ("llm", "unchop", "llm", "detokenize()", 11, "llm.unchop(pieces)",
     "Glues pieces back into text.",
     "Recolle des morceaux en texte."),
    ("llm", "count_pieces", "llm", "count_tokens()", 11, 'llm.count_pieces("hello world")',
     "How many pieces a text makes.",
     "Combien de morceaux fait un texte."),

    # ---- keeping
    ("brain", "keep", "brain", "save()", 7, 'bro.keep("digits.smol")',
     "Keeps the brain in a `.smol` file (safetensors: opening it never runs code).",
     "Garde le cerveau dans un fichier `.smol` (du safetensors : l'ouvrir ne lance jamais de code)."),
    ("sb", "open", "function", "load()", 7, 'sb.open("digits.smol")',
     "Opens a kept brain.",
     "Ouvre un cerveau gardé."),
    ("sb", "keep_numbers", "function", "save_weights()", 7, 'sb.keep_numbers(layer, "layer.smol")',
     "Keeps only the numbers of a layer of your own.",
     "Garde seulement les nombres d'une de tes couches."),
    ("sb", "open_numbers", "function", "load_weights()", 7, 'sb.open_numbers(layer, "layer.smol")',
     "Puts them back.",
     "Les remet."),

    # ---- errors
    ("sb", "WrongShapeError", "error", "", 4, None,
     "What came in doesn't have the expected shape. `brain \"flowers\" looks at 4 columns, but got examples of shape (3,).`",
     "Ce qui entre n'a pas la forme attendue. `brain \"flowers\" looks at 4 columns, but got examples of shape (3,).`"),
    ("sb", "TooBigError", "error", "", 9, None,
     "Not enough memory. `brain \"big\" doesn't fit in 1.0 KB, even squeezed to 4 bits: it still takes 566.4 KB.`",
     "Pas assez de mémoire. `brain \"big\" doesn't fit in 1.0 KB, even squeezed to 4 bits: it still takes 566.4 KB.`"),
    ("sb", "GaveUpError", "error", "", 4, None,
     "The numbers exploded while learning. `the numbers exploded at round 3: the loss became nan.`",
     "Les nombres ont explosé pendant l'apprentissage. `the numbers exploded at round 3: the loss became nan.`"),
    ("sb", "NoDataError", "error", "", 5, None,
     "Learning without data. `be_wrong_less... with what? the brain has no data.`",
     "Apprendre sans données. `be_wrong_less... with what? the brain has no data.`"),
    ("sb", "BadDataError", "error", "", 5, None,
     "Empty or broken data, or a missing value. `example 5 (counting from 0) has a missing value in \"total_bedrooms\".`",
     "Des données vides ou abîmées, ou une valeur manquante. `example 5 (counting from 0) has a missing value in \"total_bedrooms\".`"),
    ("sb", "NoAnswerError", "error", "", 4, None,
     "The brain doesn't know what to answer. `brain \"x\" knows how to look and think, but not what to answer.`",
     "Le cerveau ne sait pas quoi répondre. `brain \"x\" knows how to look and think, but not what to answer.`"),
    ("sb", "WrongJudgeError", "error", "", 4, None,
     "The judge doesn't fit the answers. `squared_error can't judge a brain that answers one of 3 choices.`",
     "Le juge ne va pas avec les réponses. `squared_error can't judge a brain that answers one of 3 choices.`"),
    ("sb", "NoGpuError", "error", "", 14, None,
     "No graphics card to use. `smolbrain can't use a graphics card here: CuPy is not installed`",
     "Pas de carte graphique utilisable. `smolbrain can't use a graphics card here: CuPy is not installed`"),
    ("sb", "NotFoundError", "error", "", 7, None,
     "A file or model that isn't there. `there is no file \"digts.smol\".`",
     "Un fichier ou un modèle introuvable. `there is no file \"digts.smol\".`"),
    ("sb", "NothingToBlameError", "error", "", 3, None,
     "`find_who_to_blame()` with nothing to blame. `nothing here can be blamed: none of the numbers that made this one were created with blame_me=True.`",
     "`trouver_les_coupables()` sans rien à blâmer. `nothing here can be blamed: none of the numbers that made this one were created with blame_me=True.`"),
    ("sb", "WrongThingError", "error", "", 4, None,
     "The wrong kind of thing, like a function instead of a layer. `thinks_with() needs layers, got <function squash01>.`",
     "La mauvaise sorte de chose, comme une fonction au lieu d'une couche. `thinks_with() needs layers, got <function squash01>.`"),
    ("sb", "BadFileError", "error", "", 7, None,
     "A file that isn't a `.smol`, or is damaged. `\"broken.smol\" is damaged: its numbers don't match the fingerprint written when it was kept.`",
     "Un fichier qui n'est pas un `.smol`, ou abîmé. `\"broken.smol\" is damaged: its numbers don't match the fingerprint written when it was kept.`"),
    ("sb", "NotKeptWarning", "warning", "", 7, None,
     "Something that can't go into a `.smol`, like your own judge. `its judge, my_judge, is your own function: a file can't hold a function, so it isn't kept.`",
     "Quelque chose qui ne peut pas aller dans un `.smol`, comme ton propre juge. `its judge, my_judge, is your own function: a file can't hold a function, so it isn't kept.`"),
    ("sb", "MemorizedItWarning", "warning", "", 6, None,
     "Much better on what it learned from than on new examples: it learned by heart (overfitting).",
     "Bien meilleur sur ce dont il a appris que sur de nouveaux exemples : il a appris par cœur (overfitting)."),
    ("sb", "NotLearningWarning", "warning", "", 4, None,
     "Wrong by the same amount, or more, after many rounds. `wrong by about the same amount after 12 rounds (4.0278 at first, 4.0278 at the end).`",
     "Autant d'erreurs, ou plus, après beaucoup de tours. `wrong by about the same amount after 12 rounds (4.0278 at first, 4.0278 at the end).`"),
]

# the reverse index: well-known names that aren't a serious alias of one entry
TERMS = [
    ("MLP (multilayer perceptron)", "perceptron multicouche (MLP)", ["neurons"]),
    ("CNN (convolutional network)", "réseau convolutif (CNN)", ["pattern_finder", "shrink"]),
    ("RNN, GRU", "RNN, GRU", ["remembers_order"]),
    ("transformer", "transformer", ["thinking_block", "pay_attention"]),
    ("LLM, GPT", "LLM, GPT", ["Blabber", "summon"]),
    ("autoencoder, VAE", "autoencodeur, VAE", ["itself", "fuzzy_middle"]),
    ("GNN, GCN", "GNN, GCN", ["from_graph", "ask_the_neighbors"]),
    ("GAN", "GAN", ["forger_and_detective"]),
    ("diffusion", "diffusion", ["less_noise", "dream"]),
    ("tensor", "tenseur", ["numbers"]),
    ("gradient", "gradient", ["blame", "find_who_to_blame"]),
    ("epoch", "epoch", ["be_wrong_less"]),
    ("batch size", "batch size", ["be_wrong_less"]),
    ("learning rate", "learning rate", ["be_wrong_less", "learns_like"]),
    ("tokenizer, BPE", "tokenizer, BPE", ["make_chopper", "chop"]),
    ("temperature", "température", ["make_stuff_up"]),
    ("overfitting", "overfitting", ["forget_on_purpose", "MemorizedItWarning"]),
    ("fine-tuning", "fine-tuning", ["learn_a_bit_more", "dont_touch"]),
    ("quantization", "quantization", ["squeeze", "fit_in"]),
]

# ---------------------------------------------------------------- checking

def check() -> None:
    for owner, name, *_ in E:
        if (owner, name) in INSTANCE:
            continue
        if not hasattr(OWNERS[owner], name):
            raise SystemExit(f"not in the code: {owner}.{name}")

# ---------------------------------------------------------------- French

def _reverse(table: dict[str, str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for f, e in table.items():
        out.setdefault(e, f)
    return out

FUN = _reverse(names.FONCTIONS) | _reverse(names.CLASSES)
DATA = _reverse(names.DATASETS)
METH = _reverse(names.METHODES)
PROP = _reverse(names.PROPRIETES)
KEYS = _reverse(names.MOTS_CLES)
VARIABLES = {
    "inputs": "entrees", "answers": "reponses", "learning": "apprendre", "later": "plus_tard",
    "data": "donnees", "text": "texte", "pieces": "morceaux", "vocabulary": "vocabulaire",
    "sentences": "phrases", "links": "liens", "forger": "faussaire", "detective": "detective",
    "layer": "couche", "numbers": "nombres", "image": "image", "loss": "erreur",
}
VALUES = {e: f for table in names.VALEURS.values() for f, e in table.items() if f != e}


def french_name(owner: str, name: str) -> str:
    if owner == "datasets":
        return DATA.get(name, name)
    if owner == "sb":
        return FUN.get(name, name)
    if name in METH:
        return METH[name]
    return PROP.get(name, name)


def french_code(code: str) -> str:
    code = re.sub(r"sb\.datasets\.(\w+)", lambda m: "sb.datasets." + DATA.get(m[1], m[1]), code)
    code = re.sub(r"\bsb\.(\w+)", lambda m: "sb." + FUN.get(m[1], m[1]) if m[1] != "datasets" else m[0], code)
    code = re.sub(r"(?<=\w)\.(\w+)(?=\()", lambda m: "." + METH.get(m[1], m[1]), code)
    code = re.sub(r"(?<=\w)\.(\w+)\b(?!\()", lambda m: "." + PROP.get(m[1], m[1]), code)
    code = re.sub(r"\b(\w+)=(?!=)", lambda m: KEYS.get(m[1], m[1]) + "=", code)
    code = re.sub(r"def think\(", "def reflechir(", code)
    code = re.sub(r"(?<![\w.\"/])(%s)\b(?![=(\w])" % "|".join(VARIABLES), lambda m: VARIABLES[m[1]], code)
    for e, f in VALUES.items():
        code = code.replace(f'"{e}"', f'"{f}"')
    return code


def check_french() -> None:
    """Every French name must be one smolbrain.fr knows."""
    known_methods = set(names.METHODES) | set(names.PROPRIETES)
    for owner, name, *_ in E:
        f = french_name(owner, name)
        if f == name:
            continue
        if owner == "sb" and not hasattr(fr, f):
            raise SystemExit(f"not in smolbrain.fr: sb.{f}")
        if owner == "datasets" and not hasattr(fr.datasets, f):
            raise SystemExit(f"not in smolbrain.fr: sb.datasets.{f}")
        if owner not in ("sb", "datasets") and f not in known_methods:
            raise SystemExit(f"not a French method: {f}")

# ---------------------------------------------------------------- writing

def sort_key(word: str) -> str:
    plain = unicodedata.normalize("NFD", word).encode("ascii", "ignore").decode()
    return plain.lower().lstrip("_")


def anchor(word: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", word.lower()).strip("-")


def chapter_link(n: int, french: bool) -> str:
    slug = CHAPTERS[n][1 if french else 0]
    return f"[{'ch.' if not french else 'chap.'} {n}]({'/fr/livre/' if french else '/book/'}{slug})"


def entries(french: bool) -> list[tuple[str, str]]:
    out = []
    for owner, name, kind, alias, chapter, example, en, fr_text in E:
        word = french_name(owner, name) if french else name
        shown = {"sb": "sb.", "datasets": "sb.datasets."}.get(owner, "")
        if owner in ("brain", "llm"):
            shown = "bro." if owner == "brain" else "llm."
        elif owner == "numbers":
            shown = "x."
        elif owner == "layer":
            shown = "layer." if not french else "couche."
        elif owner == "data":
            shown = "data." if not french else "donnees."
        if kind in ("error", "warning"):
            shown = "sb."
        kind_word = KINDS[kind][1 if french else 0]
        head = f'<p class="entry" id="{anchor(word)}-{anchor(KINDS[kind][0])}"><b>{word}</b> <i>{kind_word}</i></p>\n\n'
        lines = []
        text = fr_text if french else en
        lines.append(text)
        details = []
        if example:
            details.append(f"`{french_code(example) if french else example}`")
        if alias:
            label = "ailleurs" if french else "elsewhere"
            details.append(f"{label} : `{alias}`" if french else f"{label}: `{alias}`")
        if french and word != name:
            details.append(f"anglais : `{name}`")
        details.append(chapter_link(chapter, french))
        body = text + "\n\n" + " · ".join(details) + "\n"
        out.append((word, head + body))
    return out


INTRO_EN = """---
pageClass: dictionary
outline: [2, 2]
---

# Dictionary

Every name in smolbrain, from A to Z: what it is, what it does, what it's called elsewhere (PyTorch, Keras), and the chapter that builds it. At the end, the [other way round](#from-pytorch-to-smolbrain): from a well-known name to smolbrain's.

```python
import smolbrain as sb
```

`bro` is a brain, `llm` a brain that writes, `x` some numbers. Some of the *elsewhere* names also work in smolbrain: `bro.train()` is `bro.be_wrong_less()`. In French, see the [dictionnaire](/fr/reference/dictionnaire).
"""

INTRO_FR = """---
pageClass: dictionary
outline: [2, 2]
---

# Dictionnaire

Chaque nom de smolbrain en français, de A à Z : ce que c'est, ce que ça fait, comment ça s'appelle ailleurs (PyTorch, Keras), son nom anglais, et le chapitre qui le construit. À la fin, [dans l'autre sens](#de-pytorch-a-smolbrain) : d'un nom connu à celui de smolbrain.

```python
import smolbrain.fr as sb
```

`bro` est un cerveau, `llm` un cerveau qui écrit, `x` des nombres. Les noms n'ont pas d'accents (`reflechit_avec`), et les réglages sont traduits aussi : `fois=3` est `times=3`. Les noms anglais marchent toujours, et certains noms *ailleurs* aussi : `bro.train()` est `bro.se_tromper_moins()`. Les messages, eux, restent en anglais. En anglais, voir le [dictionary](/reference/dictionary).
"""


def reverse_index(french: bool, words: dict[str, str]) -> str:
    ids = {}
    for owner, name, kind, *_ in E:
        ids.setdefault(name, f"{anchor(words[name])}-{anchor(KINDS[kind][0])}")
    rows: list[tuple[str, list[str]]] = []
    for owner, name, kind, alias, *_ in E:
        if not alias:
            continue
        for a in alias.split(", "):
            rows.append((a, [name]))
    for en, fr_term, targets in TERMS:
        rows.append((fr_term if french else en, targets))
    merged: dict[str, list[str]] = {}
    for a, targets in rows:
        for t in targets:
            if t not in merged.setdefault(a, []):
                merged[a].append(t)
    title = "De PyTorch à smolbrain" if french else "From PyTorch to smolbrain"
    head = "| Ailleurs | Dans smolbrain |" if french else "| Elsewhere | In smolbrain |"
    lines = [f"## {title}", "", head, "|---|---|"]
    for a in sorted(merged, key=sort_key):
        links = ", ".join(f"[`{words[t]}`](#{ids[t]})" for t in merged[a])
        lines.append(f"| {a} | {links} |")
    return "\n".join(lines) + "\n"


def write(french: bool) -> str:
    items = sorted(entries(french), key=lambda e: (sort_key(e[0]), e[0]))
    words = {}
    for owner, name, *_ in E:
        words.setdefault(name, french_name(owner, name) if french else name)
    letters = sorted({sort_key(w)[0].upper() for w, _ in items})
    jump = " · ".join(f"[{c}](#{c.lower()})" for c in letters)
    parts = [INTRO_FR if french else INTRO_EN, f'**{jump}**\n']
    current = ""
    for word, text in items:
        letter = sort_key(word)[0].upper()
        if letter != current:
            parts.append(f"## {letter}\n")
            current = letter
        parts.append(text)
    parts.append(reverse_index(french, words))
    return "\n".join(parts)


check()
check_french()
(ROOT / "reference/dictionary.md").write_text(write(False))
(ROOT / "fr/reference/dictionnaire.md").write_text(write(True))
print(len(E), "entries")
