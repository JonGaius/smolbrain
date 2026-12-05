# smolbrain — Dictionary

> ✅ Available today: section 1, section 2 (`sb.Brain`), section 4 (data), section 5 (training, judges, steps), section 6 (resources: `budget`, `pretend_bigger_bites`, `squeeze`, `fit_in`), `sb.what_can_i_afford` in section 7, section 8 (checking), section 11 (`.smol` files), and in section 3 `sb.neurons`, `sb.pattern_finder`, `sb.shrink`, `sb.flatten`, `sb.make_it_fair`, `sb.mess_with_it`, the layers for sentences (`sb.word_to_numbers`, `sb.mash`, `sb.remembers_order`, `sb.pay_attention`, `sb.position_tag`, `sb.keep_it_steady`, `sb.shortcut`, `sb.thinking_block`), `sb.Layer` and the activations, in section 9 `dont_touch` and `touch_again`, and in section 10 `sb.Blabber`, `sb.make_chopper`, `make_stuff_up`, and since chapter 12 `sb.summon`, `talk`, `talk_with`, `act_like`, `remember_up_to`, `learn_a_bit_more` and `merge_what_it_learned`. Since chapter 13, everything that exists also has its French name with `import smolbrain.fr as sb` (see the [dictionnaire](/fr/reference/dictionnaire)), and `sb.datasets.moliere()` gives 23 plays of Molière. The rest is the plan, filled in chapter by chapter ([roadmap](/project/roadmap)).

> Ton : honnête et pince-sans-rire. Chaque fonction dit **littéralement** ce qui se passe.
> Chaque nom fun a un **alias sérieux** (colonne "Alias"), pour les gens qui viennent de PyTorch/Keras.

```python
import smolbrain as sb
```

---

## 0. Les règles de la lib

1. **Deux étages.**
   - En haut, `sb.Brain` : l'API qui se lit comme un livre.
   - En bas, `sb.numbers` + l'autograd : l'API bas niveau, quand l'étage du haut ne suffit plus.
2. **Des défauts intelligents.** Tout a une valeur par défaut raisonnable (optimiseur, loss, matériel, taille de batch). On ne règle que ce qu'on veut.
3. **Aucune magie cachée.** Tout ce que la lib décide seule peut être expliqué avec `.why()`.
4. **Des erreurs qui enseignent.** Chaque message explique le problème et dit quoi faire.
5. **Chaque nom fun a un alias sérieux.** `be_wrong_less()` et `train()` font exactement la même chose.

---

## 1. Les bases : nombres et autograd (étage du bas)

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `sb.numbers([[1, 2], [3, 4]])` | `tensor()` | Crée un tenseur |
| `sb.zeros(3, 4)` / `sb.ones(3, 4)` | `zeros()` / `ones()` | Tenseur rempli de 0 ou de 1 |
| `sb.random(3, 4)` | `randn()` | Tenseur de nombres aléatoires |
| `x.shape` | `shape` | La forme du tenseur |
| `x.reshape(4, 3)` | `reshape()` | Change la forme sans changer les nombres |
| `x.flatten()` | `flatten()` | Met tout sur une seule ligne |
| `x.T` / `x.transpose()` | `transpose()` | Les lignes deviennent des colonnes |
| `x.size` / `x.dtype` | `numel()` / `dtype` | Nombre total de valeurs / type des nombres (`float32` par défaut) |
| `x.sum(axis=0)` / `x.mean()` | `sum()` / `mean()` | Additionne / fait la moyenne, sur tout ou sur certaines dimensions |
| `x.exp()` / `x.log()` | `exp()` / `log()` | Exponentielle / logarithme de chaque nombre |
| `x.tanh()` | `tanh()` | Écrase chaque nombre entre -1 et 1 |
| `x.max(axis=0)` | `max()` | Le plus grand nombre. Seul le gagnant reçoit le blâme |
| `a @ b` sur 3 dimensions ou plus | `matmul` (batched) | Chaque paire de grilles est multipliée de son côté : `(exemples, mots, 16) @ (16, 32)` *(chapitre 10)* |
| `x[:, 2]`, `x[1:3]`, `table[mots]` | `x[...]` (indexing) | Choisit des nombres. Seuls ceux-là reçoivent du blâme ; un nombre choisi deux fois reçoit les deux *(chapitre 10)* |
| `sb.stack([a, b], axis=1)` | `torch.stack` | Empile des blocs de même forme le long d'une nouvelle dimension *(chapitre 10)* |
| `x.windows(3, step=1, pad=0)` | `unfold()` | Tous les carrés de 3 x 3 d'un lot d'images `(exemples, hauteur, largeur, cartes)`. Un pixel dans plusieurs carrés reçoit le blâme de chacun *(chapitre 8)* |
| `x > 0`, `x <= y`... | comparaisons | Des 1 (vrai) et des 0 (faux). Ne renvoient jamais de blâme |
| `x.item()` / `x.tolist()` | `item()` / `tolist()` | Un seul nombre Python / des listes Python |
| `a @ b` | `matmul()` | Multiplication de matrices |
| `sb.numbers(..., blame_me=True)` | `requires_grad` | Ce tenseur pourra recevoir sa part du blâme (gradient) |
| `loss.find_who_to_blame()` | `backward()` | Calcule les gradients : quelle part de l'erreur revient à chaque nombre |
| `x.blame` | `grad` | Le gradient de `x` |
| `x.forget_blame()` | `zero_grad()` | Remet le gradient à zéro |
| `with sb.no_blame():` | `no_grad()` | Calcule sans suivre les gradients (plus rapide, moins de mémoire) |
| `sb.draw_blame_graph(loss)` | `plot_graph()` | Dessine le graphe de calcul, pour voir d'où vient le blâme *(chapitre 6)* |

---

## 2. Construire un cerveau

> ✅ **Disponible depuis le chapitre 4** : `sb.Brain` (`Model`), `looks_at` avec `sb.columns` et `sb.image`, `thinks_with`, `answers` avec `sb.one_of`, `sb.yes_or_no`, `sb.some_of` et `sb.a_number` (les choix peuvent avoir des noms : `sb.one_of("cat", "dog")`), `forget_on_purpose`, `show_me_inside`, et `bro.guess(x)` en avance (section 8). Depuis le chapitre 11 : `sb.next_word(pieces)`. `sb.text()` n'a pas servi : `sb.Blabber` lit le texte lui-même (section 10).
>
> **Raccourcis** : `bro.looks_at(8)` = `sb.columns(8)`, `bro.looks_at((28, 28))` = `sb.image(28, 28)`, `bro.thinks_with(16, 16)` = deux `sb.neurons(16)`, `bro.answers("cat", "dog")` = `sb.one_of("cat", "dog")`.
> **Deviné** : sans `looks_at` ni `answers`, le cerveau les devine à la première `be_wrong_less`, à partir des données, et affiche ce qu'il a deviné. Des entiers 0, 1, 2… sont ambigus (choix ou quantités ?) : il refuse de deviner (`NoAnswerError`).

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `sb.Brain("name")` | `Model` | Crée un modèle vide |
| `bro.looks_at(sb.image(28, 28))` | `input()` | Définit la forme des entrées |
| `bro.looks_at(sb.columns(8))` | `input()` | Entrée = 8 colonnes de chiffres (tableau, CSV) |
| `bro.thinks_with(layer1, layer2, ...)` | `layers()` | Ajoute des couches (voir section 3) |
| `bro.answers(sb.one_of(10))` | `output()` | Sortie = un choix parmi 10 (classification) |
| `bro.answers(sb.yes_or_no())` | `output()` | Sortie = oui/non (classification binaire) |
| `bro.answers(sb.a_number())` | `output()` | Sortie = un nombre (régression) |
| `bro.answers(sb.some_of(5))` | `output()` | Sortie = plusieurs choix possibles en même temps (multi-label) |
| `bro.answers(sb.next_word(pieces))` | `output()` | Sortie = le morceau de texte suivant, après chaque morceau (modèle de langage). `sb.Blabber` le règle tout seul *(chapitre 11)* |
| `bro.forget_on_purpose(0.2)` | `dropout()` | Oublie 20 % des neurones au hasard pour ne pas apprendre par cœur |
| `bro.show_me_inside()` | `summary()` | Affiche les couches, le nombre de poids et la taille du modèle |

**Faire sa propre couche :**

```python
class Doubler(sb.Layer):
    def think(self, x):        # alias: forward()
        return x * 2
```

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `layer(x)` | `forward()` | Fait réfléchir la couche (appelle `think`) |
| `layer.learnable()` | `parameters()` | Tous les nombres que la couche peut apprendre, y compris ceux des couches qu'elle contient |
| `layer.forget_blame()` | `zero_grad()` | Efface le blâme de tous ces nombres |

---

## 3. Les types de couches

> ✅ **Disponible depuis le chapitre 8** : `sb.pattern_finder(count, size=3, step=1, keep_size=False, inputs=None, then=sb.ignore_negatives)` (`Conv2d`, `Conv2D`), `sb.shrink(size=2)` (`MaxPool2d`, `MaxPooling2D`), et `sb.mess_with_it(shift=2, rotate=10, zoom=0.1, flip=False)` (`augment`, `RandomAugment`), une **couche** qui ne fait quelque chose que pendant l'apprentissage, comme `forget_on_purpose`. `mess_with_it(...).on(data)` abîme une copie d'un dataset une fois, pour tester. Les images ont la forme `(hauteur, largeur)` en gris, `(hauteur, largeur, 3)` en couleurs (les couleurs en dernier, comme Keras). Voir le [chapitre 8](/book/08-seeing-things).

> ✅ **Disponible depuis le chapitre 10**, pour les phrases (forme `(exemples, mots, nombres par mot)`) : `sb.word_to_numbers(size, words=None)` (`Embedding`), `sb.mash()` (`GlobalAveragePooling1D`), `sb.remembers_order(size, kind="gru", every_step=False)` (`GRU`, et `sb.RNN` pour `kind="simple"`), `sb.pay_attention(heads=1)` (`MultiHeadAttention`, sans masque), `sb.position_tag()` (`PositionalEmbedding`, appris), `sb.keep_it_steady()` (`LayerNorm` ; pas de `BatchNorm`), `sb.shortcut(*layers)` (`Residual`), `sb.thinking_block(heads=1, wider=4)` (`TransformerBlock`, pre-norm). Voir le [chapitre 10](/book/10-paying-attention).
> ✅ **Depuis le chapitre 11** : `only_looks_back=True` sur `pay_attention` et `thinking_block` (attention *causale* : chaque mot ne regarde que lui-même et les mots d'avant), et `sb.neurons` marche sur chaque mot d'un bloc `(exemples, mots, nombres)`.
> ✅ **Depuis le chapitre 12**, ce qu'ajoutent les vrais LLM : `sb.keep_it_steady(center=False)` (`RMSNorm`), `sb.pay_attention(heads, share_labels=3, spins=True, spin_speed=10_000, biases=False)` (attention à requêtes groupées, *GQA*, et positions tournantes, *RoPE*), `sb.thinking_block(..., middle=1536, gated=True, center=False, biases=False)` (neurones à porte, *SwiGLU*), l'activation `sb.swish` (`silu`), et `sb.LittleChange` (LoRA). Voir le [chapitre 12](/book/12-learning-a-bit-more).
> ✅ **Depuis les chapitres 15 à 17** (des chapitres bonus) : `sb.unshrink(size=2)` (`Upsample`, `UpSampling2D`), `sb.fuzzy_middle(size)` (`Reparameterize`), `sb.ask_the_neighbors(count, then=sb.ignore_negatives)` (`GCNConv`, `GraphConv`), et les cerveaux qui se recopient, qui apprennent d'un graphe et qui inventent (ci-dessous). Toute couche peut ajouter son propre coût pendant l'apprentissage avec `self.also_wrong_by(cout)`. Voir les chapitres [15](/book/15-copying-itself), [16](/book/16-who-knows-whom) et [17](/book/17-making-things-up).

### Les types de réseaux

Où trouver chaque architecture connue, et ce qui la construit dans smolbrain.

| Architecture | Dans smolbrain | Chapitre |
|---|---|---|
| Réseau de neurones simple, **perceptron multicouche (MLP)** | `sb.neurons`, `bro.thinks_with(64, 64)` | [2](/book/02-neurons), [4](/book/04-building-a-brain) |
| **Réseau convolutif (CNN)** | `sb.pattern_finder` (`Conv2d`), `sb.shrink` (`MaxPool2d`) | [8](/book/08-seeing-things) |
| **Réseau récurrent (RNN)**, **GRU** | `sb.remembers_order` (`GRU`, `RNN`) | [10](/book/10-paying-attention) |
| **Attention**, **transformer** | `sb.pay_attention` (`MultiHeadAttention`), `sb.thinking_block` (`TransformerBlock`) | [10](/book/10-paying-attention) |
| **Grand modèle de langage (LLM)**, type GPT, tokenizer BPE | `sb.Blabber`, `sb.make_chopper` | [11](/book/11-brains-that-write) |
| LLM pré-entraîné, fine-tuning, **LoRA**, **QLoRA** | `sb.summon`, `bro.learn_a_bit_more` | [12](/book/12-learning-a-bit-more) |
| **Autoencodeur**, **autoencodeur variationnel (VAE)** | `sb.itself` (`autoencoder`), `sb.fuzzy_middle` (`Reparameterize`) | [15](/book/15-copying-itself) |
| **Réseau sur graphe (GNN)**, **GCN** | `sb.from_graph`, `sb.ask_the_neighbors` (`GCNConv`) | [16](/book/16-who-knows-whom) |
| **Réseau antagoniste génératif (GAN)** | `sb.forger_and_detective` (`GAN`) | [17](/book/17-making-things-up) |
| **Modèle de diffusion** (DDPM) | `sb.less_noise` (`diffusion`), `bro.dream` | [17](/book/17-making-things-up) |

### Couches

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `sb.neurons(128)` | `Dense` / `Linear` | Couche classique : 128 neurones connectés à tout |
| `sb.neurons(128, inputs=784)` | `Dense(784, 128)` | Pareil, en créant les poids tout de suite (sinon : au premier passage) |
| `sb.pattern_finder(32, size=3)` | `Conv2d` | Cherche 32 motifs de 3 x 3 pixels (bords, formes) partout dans une image. Donne une carte par motif |
| `sb.pattern_finder(32, keep_size=True)` | `padding="same"` | Pareil, avec un bord de zéros : les cartes gardent la taille de l'image |
| `sb.pattern_finder(32, step=2)` | `stride=2` | Avance le motif de 2 pixels à la fois : des cartes 2 fois plus petites |
| `sb.shrink(2)` | `MaxPool2d` | Garde le plus grand nombre de chaque carré de 2 x 2 : l'image devient 2 fois plus petite dans chaque sens |
| `sb.flatten()` | `Flatten` | Transforme une image en une ligne de nombres |
| `sb.word_to_numbers(64)` | `Embedding` | Donne à chaque mot une liste de 64 nombres, apprise. Le nombre de mots vient du vocabulaire |
| `sb.mash()` | `GlobalAveragePooling1D` | La moyenne des mots d'une phrase : une seule liste de nombres. L'ordre est perdu |
| `sb.remembers_order(64)` | `GRU` | Lit une phrase dans l'ordre, un mot à la fois, et garde un résumé de 64 nombres. Ses portes l'empêchent d'oublier le début |
| `sb.remembers_order(64, kind="simple")` | `RNN` | Pareil, sans portes : le blâme s'efface sur les longues phrases |
| `sb.remembers_order(64, every_step=True)` | `return_sequences=True` | Donne la mémoire après chaque mot, pour une autre couche qui lit derrière |
| `sb.pay_attention(heads=4)` | `MultiHeadAttention` | Chaque mot pose une question, la compare avec l'étiquette de chaque mot, et prend leurs contenus |
| `sb.position_tag()` | `PositionalEmbedding` | Ajoute à chaque mot une liste de nombres pour sa place, apprise. Sans elle, l'attention ne voit pas l'ordre |
| `sb.keep_it_steady()` | `LayerNorm` | Donne aux nombres de chaque mot une moyenne de 0 et un écart de 1 |
| `sb.keep_it_steady(center=False)` | `RMSNorm` | Divise seulement les nombres par leur taille, sans enlever la moyenne : moins cher, aussi bien *(chapitre 12)* |
| `sb.pay_attention(9, share_labels=3)` | GQA | Les 9 têtes se partagent 3 jeux d'étiquettes et de contenus : moins à garder en mémoire en écrivant *(chapitre 12)* |
| `sb.pay_attention(4, spins=True)` | RoPE | La place de chaque mot fait tourner ses questions et étiquettes : le score dépend de la distance entre deux mots, plus besoin de `position_tag` *(chapitre 12)* |
| `sb.thinking_block(9, middle=1536, gated=True)` | SwiGLU | Une moitié des neurones du milieu ouvre ou ferme une porte sur l'autre *(chapitre 12)* |
| `sb.shortcut(*layers)` | `Residual` | Ajoute ce qui entre à ce que donnent ses couches. Aide les réseaux profonds |
| `sb.thinking_block(heads=4)` | `TransformerBlock` | Un bloc de transformer : attention puis neurones sur chaque mot, avec `keep_it_steady` et des raccourcis |
| `sb.thinking_block(4, only_looks_back=True)` | masque causal | Pareil, mais chaque mot ne regarde jamais les mots d'après : pour un cerveau qui écrit *(chapitre 11)* |
| `sb.unshrink(2)` | `Upsample` / `UpSampling2D` | Le contraire de `shrink` : chaque pixel devient un carré de 2 x 2 *(chapitre 15)* |
| `sb.fuzzy_middle(8)` | `Reparameterize` (VAE) | Au milieu d'un autoencodeur : 8 nombres un peu flous (une moyenne et un étalement, appris), pour pouvoir en inventer de nouveaux. Ajoute son propre coût : rester près de 0, étalé de 1 *(chapitre 15)* |
| `sb.ask_the_neighbors(64)` | `GCNConv` / `GraphConv` | Chaque point d'un graphe fait la moyenne de lui-même et de ses voisins, puis 64 neurones réfléchissent. Deux couches : les voisins des voisins *(chapitre 16)* |

### D'autres sortes de cerveaux (chapitres bonus)

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `bro.answers(sb.itself())` | `autoencoder` | La réponse est l'exemple lui-même : le cerveau apprend à se recopier à travers un passage étroit. Pas besoin des réponses des données *(chapitre 15)* |
| `bro.copies_of(data)` | `reconstruct()` | Les copies du cerveau, comme un dataset, avec les réponses des originaux *(chapitre 15)* |
| `sb.from_graph(points, links, answers)` | `Data` (PyG) | Des données en graphe : des points avec leurs nombres, et qui est relié à qui. `None` pour les réponses inconnues ; `split` cache des réponses, sans couper le graphe *(chapitre 16)* |
| `sb.forger_and_detective(forger, detective, ideas=16)` | `GAN` | Un faussaire transforme 16 nombres au hasard en image, un détective dit « vraie ou fausse ? ». Ils apprennent l'un contre l'autre avec `be_wrong_less(data)` *(chapitre 17)* |
| `bro.answers(sb.less_noise(steps=100))` | `diffusion` | Le cerveau apprend à retrouver l'image propre sous du bruit, de presque rien à que du bruit, en 100 niveaux *(chapitre 17)* |
| `bro.dream(10)` | `sample()` | Invente 10 nouveaux exemples : un milieu flou, un faussaire, ou du bruit nettoyé 100 fois *(chapitres 15 et 17)* |
| `bro.dream(4, every=25)` | | Pareil pour un cerveau `less_noise`, avec les images tous les 25 pas : on les voit sortir du bruit *(chapitre 17)* |

### Activations

Par défaut, `sb.neurons()` utilise `ignore_negatives`. Pour changer : `sb.neurons(128, then=sb.squash01)`. Sans activation : `then=None`.
Chaque activation s'utilise aussi seule : `sb.squash01(x)`.

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `sb.ignore_negatives` | `relu` | Remplace les nombres négatifs par 0. C'est tout. |
| `sb.smooth_ignore_negatives` | `gelu` | Pareil, mais en douceur (utilisé dans les LLM) |
| `sb.swish` | `silu` | Chaque nombre fois `squash01` de lui-même : presque la même courbe, moins chère (Llama, SmolLM) *(chapitre 12)* |
| `sb.squash01` | `sigmoid` | Écrase tout entre 0 et 1 |
| `sb.squash_both_ways` | `tanh` | Écrase tout entre -1 et 1 |
| `sb.into_percentages` | `softmax` | Transforme des scores en pourcentages qui font 100 % |

---

## 4. Les données

> ✅ **Disponible depuis le chapitre 5** : `sb.Dataset`, `sb.from_lists`, `sb.from_csv` (`read_csv`, avec `answer=` et `ignore=`), `sb.split`, `sb.shuffle`, `sb.peek` (`head`), `data.right_answers()`, `bro.here_is_stuff(data)`, et `sb.datasets.flowers()`, `houses()`, `digits()`, `clothes()` (avec `test_set=True` pour les deux derniers). `sb.make_it_fair()` est devenu une **couche** (section 3), pour que le cerveau garde l'échelle.
> ✅ **Depuis le chapitre 10** : `sb.from_sentences(sentences, answers, length=None)` (`TextVectorization`, en très simple) : le vocabulaire (`data.vocabulary`), un numéro par mot, `""` pour compléter, `"?"` pour les mots inconnus ; `sb.sentences(length, vocabulary)` pour `looks_at` ; `bro.guess("the cat saw the dog")` lit du texte ; `sb.datasets.who_did_it(count=10_000, chatter=True)`.
> ✅ **Depuis le chapitre 8** : `sb.from_folder(folder, size=, colors=)` (`ImageFolder`), qui lit les PNG tout seul (et les JPEG avec Pillow, s'il est installé), et `sb.to_folder(data, folder)` (`save_images`), son contraire. `mess_with_it` est une couche (section 3).
> ✅ **Depuis le chapitre 11** : `sb.from_text(file)` (`TextDataset`) donne un `sb.Text`, un texte entier ; `sb.split(text, keep_for_later=0.1)` garde la **fin** du texte pour plus tard, sans mélanger ; `sb.peek(text)` montre ses premières lignes ; `sb.datasets.shakespeare()` (TinyShakespeare, 1,1 million de caractères).

### Charger

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `sb.from_folder("cats_and_dogs/")` | `ImageFolder` | Charge des images. Le nom de chaque sous-dossier = la réponse |
| `sb.from_folder("pets/", size=(64, 64))` | `Resize` | Pareil, en étirant toutes les images à la même taille |
| `sb.to_folder(data, "some_digits/")` | `save_images()` | Écrit les images d'un dataset en fichiers PNG, un dossier par réponse |
| `sb.from_csv("houses.csv", answer="price")` | `read_csv()` | Charge un tableau, avec la colonne à prédire |
| `sb.from_text("book.txt")` | `TextDataset` | Charge du texte brut, en entier *(chapitre 11)* |
| `sb.from_sentences(sentences, answers)` | `TextVectorization` | Des phrases : chaque mot devient son numéro dans le vocabulaire, les phrases courtes sont complétées *(chapitre 10)* |
| `sb.from_lists(inputs, answers)` | `TensorDataset` | Charge des données déjà en mémoire. Des noms deviennent des choix, par ordre alphabétique |

### Datasets intégrés

| Fonction | Alias | Ce que c'est |
|---|---|---|
| `sb.datasets.digits()` | `MNIST` | Chiffres écrits à la main |
| `sb.datasets.clothes()` | `FashionMNIST` | Petites images de vêtements |
| `sb.datasets.flowers()` | `Iris` | 150 fleurs mesurées, le classique |
| `sb.datasets.houses()` | `California Housing` | Prix de maisons, pour la régression |
| `sb.datasets.who_did_it()` | | 10 000 petites phrases sur deux animaux : lequel l'a fait ? Seul l'ordre des mots le dit. Fabriqué par smolbrain *(chapitre 10)* |
| `sb.datasets.shakespeare()` | `TinyShakespeare` | Les pièces de Shakespeare, 1,1 million de caractères : du texte pour entraîner un mini LLM *(chapitre 11)* |
| `sb.datasets.moliere()` | | 23 pièces de Molière, en français, 1,4 million de caractères (Project Gutenberg, sans les notes de l'éditeur) *(chapitre 13)* |
| `sb.datasets.school()` | | Un graphe : 400 élèves, leurs goûts, leurs amitiés, et leur club parmi 4. Fabriqué par smolbrain *(chapitre 16)* |

### Préparer

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `bro.here_is_stuff(data)` | `fit_data()` | Donne les données d'entraînement |
| `sb.split(data, keep_for_later=0.2)` | `train_test_split()` | Met 20 % des données de côté pour tester plus tard |
| `sb.shuffle(data)` | `shuffle()` | Mélange, pour que le cerveau ne retienne pas l'ordre |
| `bro.thinks_with(sb.make_it_fair(), ...)` | `Normalization` | Couche, en premier : met toutes les colonnes à la même échelle, apprise sur les données d'entraînement, et s'en souvient |
| `sb.make_it_fair(fill_missing=True)` | `SimpleImputer` | Pareil, et remplace les valeurs manquantes par la moyenne de la colonne |
| `data.right_answers()` | `y` | Les bonnes réponses, avec les mêmes mots que `bro.guess()` |
| `bro.thinks_with(sb.mess_with_it(), ...)` | `augment()` | Couche, en premier : pendant l'apprentissage, déplace, tourne et zoome chaque image un peu, au hasard. Plus d'exemples, gratuitement |
| `sb.mess_with_it(flip=True, rotate=15, zoom=0.1)` | `RandomFlip`... | Pareil, en retournant aussi la moitié des images (bien pour des chats, pas pour des chiffres) |
| `sb.mess_with_it(shift=3).on(test_data)` | | Une copie abîmée d'un dataset, une fois : pour tester un cerveau sur des images moins sages |
| `sb.peek(data, 5)` | `head()` | Montre 5 exemples, pour vérifier ce qu'on donne au cerveau. Les images sont dessinées avec des caractères |

---

## 5. Apprendre

> ✅ **Depuis le chapitre 4**, les méthodes du cerveau : `bro.be_wrong_less(inputs, answers, times=, step=, carefully=, bite_size=, quiet=)`, `bro.how_wrong(inputs, answers)`, `learns_like`, `judged_by` (refuse les juges qui ne collent pas avec `answers()`), `slow_down_over_time`, `calm_down`, `stop_when_bored`, et `bro.history`. Les données passent dans l'appel jusqu'au chapitre 5 (`here_is_stuff`).
>
> ✅ **Disponible depuis le chapitre 3**, en fonction : `sb.be_wrong_less(bro, inputs, answers, times=, judged_by=, learns_like=, step=, carefully=, bite_size=, calm_down=, slow_down_over_time=, stop_when_bored=, quiet=)` (alias `train`), qui renvoie un `History`, et `sb.how_wrong(brain, inputs, answers)` (alias `compute_loss`).
> Juges : `sb.squared_error` (`mse`), `sb.surprise` (`cross_entropy`), `sb.yes_no_surprise` (`binary_cross_entropy`).
> Pas : `sb.SmartSteps` (`Adam`, par défaut), `sb.PlainSteps` (`SGD`), et `"adamw"`. Rails : `sb.calm_down(numbers, limit)` (`clip_gradients`).
> `save_progress_every` et `continue_from` arrivent au chapitre 7.

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `bro.be_wrong_less(times=5)` | `train()` | Entraîne pendant 5 epochs. Parce que c'est exactement ce qu'est l'entraînement |
| `bro.be_wrong_less(times=5, carefully=True)` | `train(lr=small)` | Learning rate plus petit : plus lent mais plus sûr |
| `bro.be_wrong_less(times=5, step=0.001)` | `train(lr=0.001)` | Learning rate exact, pour ceux qui savent |
| `bro.how_wrong()` | `loss()` | Mesure à quel point le cerveau se trompe |
| `bro.learns_like("adam")` | `optimizer=` | Choisit la méthode d'apprentissage (`"adam"` par défaut, `"sgd"`, `"adamw"`…) |
| `bro.judged_by("cross_entropy")` | `loss=` | Choisit comment on mesure l'erreur (choisie automatiquement selon `answers()`) |
| `bro.slow_down_over_time()` | `lr_scheduler` | Réduit le learning rate au fil de l'entraînement |
| `bro.calm_down()` | `clip_gradients()` | Empêche le cerveau de sur-réagir à une erreur |
| `bro.stop_when_bored(patience=3)` | `early_stopping()` | Arrête si ça ne progresse plus pendant 3 rounds |
| `bro.save_progress_every(1)` | `checkpoint()` | Sauvegarde après chaque round, au cas où |
| `bro.continue_from("checkpoint.smol")` | `resume()` | Reprend un entraînement interrompu |
| `sb.same_luck(42)` | `seed()` | Même hasard à chaque fois : des résultats reproductibles |

---

## 6. Économiser les ressources

Le cœur de smolbrain.

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `bro.budget(data, bite_size=)` | `estimate_memory()` | Estime la mémoire nécessaire **avant** de lancer quoi que ce soit, ligne par ligne (nombres, blâme, mémoire des pas, un pas, une bouchée, données), et dit si ça rentre dans la mémoire libre |
| `bite_size=32` (dans `be_wrong_less`) | `batch_size=` | Nombre d'exemples traités en même temps (moins = moins de mémoire) |
| `bro.pretend_bigger_bites(4)` | `gradient_accumulation()` | Un pas toutes les 4 bouchées, avec leur blâme additionné : les pas d'une bouchée 4× plus grosse, la mémoire d'une petite. Aussi `pretend_bigger_bites=` dans `sb.be_wrong_less` |
| `bro.squeeze(8)` | `quantize()` | Range chaque poids en 8 bits (un entier de -127 à 127 et une échelle par neurone) ou en 16 bits (`float16`) : 4 ou 2 fois plus petit. Le cerveau répond, mais n'apprend plus. Gardé serré dans le `.smol` |
| `bro.fit_in("150KB")` | | Serre juste assez (16 bits, sinon 8) pour tenir dans cette mémoire. `TooBigError` si même 8 bits ne suffit pas |
| `bro.use_smaller_numbers()` | `mixed_precision` | Calcule en 16 bits au lieu de 32 : deux fois moins de mémoire *(chapitre 14 : sur processeur avec NumPy, les `float16` sont des centaines de fois plus lents)* |
| `bro.squeeze(4)` | `quantize(4)` | 4 bits par poids (de -7 à 7, deux par octet), une échelle pour chaque groupe de 32 poids d'un neurone : environ 7 fois plus petit. `fit_in` l'essaie après 8 bits *(chapitre 12, avec QLoRA)* |
| `bro.trade_speed_for_memory()` | `gradient_checkpointing` | Recalcule au lieu de stocker : plus lent, mais beaucoup moins de mémoire |
| `bro.load_only_when_needed()` | `mmap` / `lazy_load` | Lit les poids sur le disque au lieu de tout mettre en RAM |
| `bro.trim_useless(0.3)` | `prune()` | Supprime les 30 % de connexions les moins utiles |
| `big.teach(small)` | `distill()` | Un gros cerveau entraîne un petit à l'imiter |

> ✅ **Disponible depuis le chapitre 9** : `bro.budget()`, `pretend_bigger_bites`, `bro.squeeze(16 / 8)` et `bro.fit_in()`, avec leurs alias. `bro.weigh()` et `show_me_inside()` disent si un cerveau est serré. Le reste de la section est le plan. Voir le [chapitre 9](/book/09-doing-more-with-less).

---

## 7. Le matériel

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `sb.what_can_i_afford()` | `system_info()` | Montre la mémoire (totale et libre), les cœurs, et le système. La carte graphique n'est pas utilisée : smolbrain calcule avec le processeur *(chapitre 9)* |
| `sb.run_on("auto")` | `set_backend()` | Choisit le moteur de calcul : `"native"` (NumPy + boucles en C pour les tables serrées, compilées au premier usage) si l'ordinateur a un compilateur C, sinon `"numpy"`. Dit lequel tourne *(chapitre 14)* |
| `sb.run_on("native" / "numpy")` | `set_backend()` | Force un moteur. `"native"` sans compilateur → `NotFoundError` *(chapitre 14)* |
| `sb.run_on("gpu")` | `set_backend("gpu")` | Calcule sur une carte graphique NVIDIA, avec CuPy (`pip install smolbrain[gpu]`). À appeler en premier, avant le cerveau et les données. Pas de carte ou pas de CuPy → `NoGpuError` ; `"mps"` → `NoGpuError` (NVIDIA seulement) *(chapitre 14)* |
| `sb.engine()` | — | Le nom du moteur qui calcule en ce moment *(chapitre 14)* |
| `sb.what_do_i_have()` | `device_info()` | Liste le matériel détecté |
| `bro.use_cores(4)` | `num_threads` | Nombre de cœurs CPU à utiliser |

---

## 8. Vérifier et observer

> ✅ **Disponible depuis le chapitre 6** : toute la section, avec ses alias. En plus : `bro.be_wrong_less(..., check_with=later)` mesure le cerveau sur des données dont il n'apprend pas, après chaque tour (`validation_data` chez Keras), et `stop_when_bored` les surveille ; `bro.show_progress(picture=True)` utilise matplotlib (`pip install "smolbrain[plot]"`) ; `data.example(i)` donne un seul exemple ; `prove_it` lance `MemorizedItWarning` quand le cerveau fait 10 points de mieux sur ce dont il a appris. `bro.why()` dit ses choix d'aujourd'hui (regard, réponses, dernière couche, juge, pas, bouchées, `make_it_fair`, entraînement, preuve) ; depuis le chapitre 9, aussi `pretend_bigger_bites` et `squeeze`. Voir le [chapitre 6](/book/06-did-it-really-learn).

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `bro.prove_it(test_data)` | `evaluate()` | Teste sur des données jamais vues |
| `bro.guess(x)` | `predict()` | Fait une prédiction. Un modèle devine, toujours |
| `bro.how_sure(x)` | `predict_proba()` | Donne le niveau de confiance de la prédiction |
| `bro.show_progress()` | `plot_history()` | Dessine la courbe de l'erreur au fil des rounds |
| `bro.history` | `history` | Les chiffres bruts de chaque round |
| `bro.where_it_fails(test_data)` | `confusion_matrix()` | Montre ce qu'il confond (ex : les 4 pris pour des 9) |
| `bro.worst_guesses(test_data, 10)` | `top_errors()` | Les 10 exemples où il s'est le plus trompé |
| `bro.what_it_looks_at(image)` | `saliency_map()` | Montre quelles parties de l'image ont compté |
| `bro.what_it_sees(image)` | `feature_maps()` | Dessine les cartes d'un `pattern_finder` : où il a trouvé chacun de ses motifs *(chapitre 8)* |
| `bro.who_looks_at_whom("the dog was seen by the cat")` | `attention_map()` | Pour une phrase : combien chaque mot a regardé chaque mot, en %. `head=` pour une seule tête *(chapitre 10)* |
| `bro.why()` | `explain()` | Explique ses choix (architecture, réglages auto, quantization, résultats) |

---

## 9. Réutiliser un cerveau existant (transfer learning)

> ✅ **Depuis le chapitre 12** : `bro.dont_touch(*layers)` (`freeze`, tout le cerveau si rien n'est donné) et `bro.touch_again()` (`unfreeze`), gardés dans le `.smol`. `new_answers` et les cerveaux d'images pré-entraînés restent le plan. Voir le [chapitre 12](/book/12-learning-a-bit-more).

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `sb.summon("smollm2-135m")` | `from_pretrained()` | Charge un modèle **déjà entraîné** par quelqu'un d'autre (pour l'instant, des LLM : section 10) |
| `bro.dont_touch(bro.layers[:-1])` | `freeze()` | Ces couches n'apprennent plus |
| `bro.touch_again()` | `unfreeze()` | Elles réapprennent |
| `bro.new_answers(sb.one_of(3))` | `replace_head()` | Remplace la sortie pour une nouvelle tâche |

---

## 10. Les LLM

> ✅ **Disponible depuis le chapitre 11** : `sb.Blabber(name, size="tiny" | "small" | "medium", context=64, chopper=None)` (`GPT`), `here_is_stuff(text)`, `be_wrong_less(text, times=1, check_with=)`, `how_wrong(text)`, `make_stuff_up(prompt, max_pieces=200, weirdness=1.0, stop_at=None, live=False)` (`generate`, avec `max_tokens`, `temperature`, `stop`, `stream`), `guess(text)` et `how_sure(text, count=5)` pour le morceau suivant, `chop`, `unchop`, `count_pieces`, et `sb.make_chopper(text, pieces=None)` (`train_tokenizer`) : une lettre par morceau, ou du BPE jusqu'à `pieces`. Un Blabber se garde dans un `.smol` avec son découpeur. `max_words` est devenu `max_pieces` : on compte des morceaux, pas des mots. Voir le [chapitre 11](/book/11-brains-that-write).

> ✅ **Depuis le chapitre 12** : `sb.summon("smollm2-135m")` (`from_pretrained`, SmolLM2-135M-Instruct de Hugging Face, ou un dossier avec `config.json`, `tokenizer.json` et `model.safetensors` d'un modèle bâti comme Llama), `talk_with(conversation)`, `talk()`, `chat_with()` (`chat`), `act_like(role)` (`system_prompt`), `remember_up_to(pieces)` (`context_length`), `learn_a_bit_more(text | dossier | paires, times=1, rank=8, where=("questions", "contents"), fit_in=None)` (`finetune`, LoRA ; QLoRA avec `fit_in`) et `merge_what_it_learned()` (`merge_lora`). Un cerveau qui tourne (`spins`) garde ce qu'il a lu en écrivant (*KV cache*). Une réponse de `-1` veut dire « rien à deviner » pour `surprise`. Voir le [chapitre 12](/book/12-learning-a-bit-more).

### Utiliser

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `sb.summon("smollm2-135m")` | `from_pretrained()` | Charge un LLM existant : SmolLM2-135M-Instruct, 135 millions de nombres, qui sait discuter |
| `llm.fit_in("4GB")` | `quantize()` | Compresse le modèle pour qu'il tienne en mémoire |
| `llm.make_stuff_up("prompt")` | `generate()` | Génère du texte. Littéralement ce que fait un LLM |
| `llm.make_stuff_up("...", weirdness=0.8)` | `temperature=` | Plus c'est haut, plus c'est créatif (et faux) |
| `llm.make_stuff_up("...", max_pieces=200)` | `max_tokens=` | Limite la longueur de la réponse, en morceaux |
| `llm.guess("To be, or not to b")` | `predict()` | Le morceau le plus probable juste après |
| `llm.how_sure("To be, or not to b")` | `predict_proba()` | Les 5 morceaux les plus probables juste après, avec leurs chances |
| `llm.make_stuff_up("...", stop_at="\n\n")` | `stop=` | S'arrête quand ce texte apparaît |
| `llm.make_stuff_up("...", live=True)` | `stream=True` | Affiche les mots au fur et à mesure |
| `llm.act_like("a grumpy librarian")` | `system_prompt` | Donne un rôle au modèle |
| `llm.talk()` | `chat()` | Lance une conversation dans le terminal |
| `llm.talk_with(history)` | `chat(messages)` | Continue une conversation existante : une question, une liste de messages, ou des `{"role": ..., "content": ...}` |
| `llm.remember_up_to(2048)` | `context_length` | Taille de la mémoire de conversation (en tokens) |

### Les tokens

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `llm.chop("hello world")` | `tokenize()` | Découpe le texte en morceaux (tokens) |
| `llm.unchop(tokens)` | `detokenize()` | Recolle les morceaux en texte |
| `llm.count_pieces("hello world")` | `count_tokens()` | Nombre de tokens dans un texte |
| `sb.make_chopper(text)` | | Un découpeur : un morceau par lettre (caractère) du texte |
| `sb.make_chopper(text, pieces=500)` | `train_tokenizer()` | Les lettres, puis les paires les plus fréquentes collées, jusqu'à 500 morceaux (BPE) |

### Créer et entraîner

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `sb.Blabber("bard", size="tiny")` | `GPT()` | Crée un petit LLM vide : `"tiny"` (32 nombres par morceau, 2 blocs, ~32 000 poids), `"small"`, `"medium"` |
| `llm.here_is_stuff(text)` | | Le texte à apprendre, coupé en fenêtres de `context` morceaux |
| `llm.be_wrong_less(times=3, check_with=later)` | `fit()` | Apprend à deviner le morceau suivant, 3 fois tout le texte |
| `llm.how_wrong(later)` | `perplexity` (son log) | La surprise moyenne devant chaque morceau d'un texte |
| `llm.learn_a_bit_more("my_notes/")` | `finetune()` | Fine-tuning léger (LoRA en coulisses) : un texte, un dossier de `.txt`/`.md`, ou des paires `(question, réponse)` dont il n'apprend que les réponses |
| `llm.learn_a_bit_more("...", fit_in="100MB")` | `QLoRA` | Fine-tuning sur un modèle compressé, pour les petites machines |
| `llm.merge_what_it_learned()` | `merge_lora()` | Fusionne le fine-tuning dans le modèle |

---

## 11. Sauvegarder, charger, exporter

> ✅ **Disponible depuis le chapitre 7** : `bro.keep(file)` (`save`), `sb.open(file)` (`load`), `bro.weigh()` (`size`). En plus, pour tes propres couches : `sb.keep_numbers(layer, file)` (`save_weights`), `sb.open_numbers(layer, file)` (`load_weights`), `layer.what_it_knows()` (`state_dict`) et `layer.remember(numbers)` (`load_state_dict`). Un `.smol` est un fichier **safetensors** : jamais de pickle, l'ouvrir ne lance jamais de code. `sb.open` et `sb.load` ne sont pas dans `__all__`, pour que `from smolbrain import *` ne cache pas le `open` de Python. `sb.summon` est arrivé au chapitre 12 (section 10), `pack_for` plus tard. Voir le [chapitre 7](/book/07-keeping-a-brain).

| Fonction | Alias | Ce que ça fait vraiment |
|---|---|---|
| `bro.keep("digits.smol")` | `save()` | Sauvegarde **ton** modèle |
| `sb.open("digits.smol")` | `load()` | Recharge **ton** modèle |
| `sb.summon("name")` | `from_pretrained()` | Charge un modèle pré-entraîné (voir sections 9 et 10) |
| `bro.weigh()` | `size()` | Taille du modèle en mémoire et sur le disque |
| `bro.pack_for("onnx")` | `export()` | Exporte pour l'utiliser ailleurs (`"onnx"`, `"gguf"`) |

---

## 12. Erreurs et warnings

Règle : chaque message **explique le problème** et **dit quoi faire**.

### Erreurs

| Nom | Quand | Exemple de message |
|---|---|---|
| `WrongShapeError` | Entrée de mauvaise forme | `I expected (784,), you gave me (28, 28). try sb.flatten().` |
| `TooBigError` | Pas assez de mémoire | `this needs 12GB. you have 4GB. try bro.fit_in("4GB") or bro.bite_size(8).` |
| `GaveUpError` | La loss devient NaN | `the numbers exploded. try bro.calm_down() or carefully=True.` |
| `NoDataError` | Entraînement sans données | `be wrong less... at what? use here_is_stuff() first.` |
| `BadDataError` | Données vides, NaN ou corrompues | `example 5 (counting from 0) has a missing value in "total_bedrooms". try: start with sb.make_it_fair(fill_missing=True)` |
| `NoAnswerError` | `answers()` jamais défini | `I know how to look and think, but not what to answer. use bro.answers().` |
| `WrongJudgeError` | La loss ne colle pas avec la sortie | `you want one_of(10) but judged_by("mse"). use "cross_entropy" or let me choose.` |
| `NoGpuError` | `run_on("gpu")` sans carte NVIDIA ou sans CuPy | `smolbrain can't use a graphics card here: CuPy is not installed` |
| `NotFoundError` | Fichier ou modèle introuvable | `no file "digts.smol". did you mean "digits.smol"?` |
| `NothingToBlameError` | `find_who_to_blame()` sans aucun `blame_me=True` | `nothing here can be blamed: none of the numbers that made this one were created with blame_me=True.` |
| `WrongThingError` | La mauvaise sorte de chose (une fonction au lieu d'une couche…) | `thinks_with() needs layers, got <function squash01>. try: activations go inside neurons: sb.neurons(16, then=sb.squash01)` |
| `BadFileError` | Un fichier qui n'est pas un `.smol`, abîmé, ou trop récent | `"broken.smol" is damaged: its numbers don't match the fingerprint written when it was kept.` |

### Warnings

| Nom | Quand | Exemple de message |
|---|---|---|
| `NotKeptWarning` | Quelque chose ne peut pas aller dans un `.smol` (ton propre juge…) | `its judge, my_judge, is your own function: a file can't hold a function, so it isn't kept.` |
| `MemorizedItWarning` | Overfitting | `100% on training, 54% on test. it memorized instead of learning. try forget_on_purpose(0.3) or more data.` |
| `NotLearningWarning` | La loss ne bouge pas | `wrong the same amount for 10 rounds. try a bigger brain or a bigger step.` |
| `TooSlowWarning` | Tourne sur CPU alors qu'un GPU est dispo | `you have a GPU and I'm on CPU. try run_on("auto").` |
| `UnfairDataWarning` | Classes déséquilibrées | `95% of your examples are "cat". I could say "cat" every time and be 95% right.` |
| `TooMuchChoppingWarning` | Une phrase plus longue que ce que le cerveau lit : la fin est coupée (chapitre 10). Plus tard : le prompt dépasse la mémoire du LLM | `your prompt is 3000 tokens, I remember 2048. the beginning will be forgotten.` |

---

## 13. Exemples complets

### Reconnaître des chiffres

```python
import smolbrain as sb

sb.same_luck(0)
learning, later = sb.split(sb.datasets.digits(), keep_for_later=0.2)

bro = sb.Brain("tough digits")
bro.thinks_with(
    sb.mess_with_it(),
    sb.pattern_finder(8),
    sb.shrink(2),
    sb.pattern_finder(16),
    sb.shrink(2),
    sb.flatten(),
    64,
)
bro.here_is_stuff(learning)
bro.be_wrong_less(times=3)

bro.prove_it(later)
# right 11,695 times out of 12,000: 97.5%  (27,562 numbers, chapitre 8)

bro.where_it_fails(later)
bro.keep("digits")
```

### Prédire un prix (tableau CSV)

```python
houses = sb.from_csv("houses.csv", answer="price")

bro = sb.Brain("house pricer")
bro.looks_at(sb.columns(8))
bro.thinks_with(sb.make_it_fair(fill_missing=True), sb.neurons(64), sb.neurons(32))
bro.answers(sb.a_number())

bro.here_is_stuff(houses)
bro.stop_when_bored(patience=5)
bro.be_wrong_less(times=50, carefully=True)

bro.guess(my_house)
# 312,000 (give or take 18,000)
```

### Réutiliser un cerveau existant

```python
bro = sb.summon("image-brain-small")  # plus tard : pas encore de cerveau d'images à invoquer
bro.dont_touch(bro.layers[:-1])
bro.new_answers(sb.one_of(2))

bro.here_is_stuff(sb.from_folder("cats_and_dogs/"))
bro.be_wrong_less(times=3)
```

### Un mini LLM de zéro

```python
text = sb.datasets.shakespeare()

learning, later = sb.split(text, keep_for_later=0.1)

llm = sb.Blabber("bard", size="tiny")
llm.here_is_stuff(learning)
llm.budget()

llm.be_wrong_less(times=3, check_with=later)
llm.make_stuff_up("ROMEO:", live=True)
```

### Fine-tuner un LLM sur une petite machine

```python
llm = sb.summon("smollm2-135m")
llm.learn_a_bit_more("my_notes/", fit_in="100MB")
llm.act_like("a patient teacher")
llm.talk()

llm.why()
# its weights were squeezed to 4 bits: 621.3 MB became 87.6 MB...
# it learns a bit more with 60 little changes of rank 8 (LoRA)...
```

### L'étage du bas : autograd à la main

```python
w = sb.numbers([0.5], blame_me=True)
x = sb.numbers([2.0])
target = sb.numbers([3.0])

for _ in range(20):
    guess = w * x
    loss = (guess - target) ** 2
    loss.find_who_to_blame()
    w.data -= 0.1 * w.blame
    w.forget_blame()

print(w)   # ~1.5
```
