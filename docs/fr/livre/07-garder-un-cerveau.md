# 7. Garder un cerveau

**Noms sérieux :** sauvegarder et charger un modèle, checkpoints.

Le cerveau des chiffres met une vingtaine de secondes à s'entraîner. Ferme Python, et il disparaît : les 101 770 nombres qu'il a trouvés, les tours, tout. La prochaine fois, tu repars de nombres au hasard.

Pour un petit cerveau, c'est embêtant. Pour un gros, c'est impensable : les cerveaux derrière les chatbots s'entraînent pendant des mois, sur des milliers d'ordinateurs. Personne ne les réentraîne chaque matin. On les entraîne une fois, on les **garde** dans un fichier, et ce fichier est rouvert encore et encore, par des millions de gens.

Ce chapitre parle de ce fichier.

**Tu vas apprendre :**

- comment garder un cerveau dans un fichier `.smol`, et le rouvrir ;
- ce qu'il y a dans le fichier, octet par octet ;
- pourquoi certains fichiers de cerveaux sont dangereux à ouvrir, et pourquoi les `.smol` ne le sont pas ;
- quelle place prend un cerveau, avec `weigh` (« peser ») ;
- comment continuer à apprendre demain là où tu t'es arrêté aujourd'hui ;
- comment garder les nombres d'une couche que tu as écrite toi-même.

On part du cerveau des chiffres des chapitres 5 et 6 :

```python
import smolbrain as sb

chiffres = sb.datasets.digits()
sb.same_luck(0)
apprentissage, plus_tard = sb.split(chiffres, keep_for_later=0.2)

bro = sb.Brain("digits")
bro.thinks_with(sb.flatten(), 128)
bro.here_is_stuff(apprentissage)
bro.be_wrong_less(times=3)
```

## Le garder

```python
bro.keep("digits")
```

```
kept brain "digits" in digits.smol: 101,770 numbers, 399.1 KB.
```

C'est tout. Un fichier `digits.smol` est maintenant dans ton dossier. (Sans extension, `.smol` est ajouté pour toi.)

## Le rouvrir

Demain, dans un nouveau Python, sans rien entraîner :

```python
import smolbrain as sb

bro = sb.open("digits.smol")
bro   # Brain("digits": looks at 28 x 28 images, 2 layers, answers one of 10 choices)
```

C'est le même cerveau. Mêmes couches, mêmes nombres, mêmes réponses :

```python
plus_tard = ...   # les mêmes 12 000 chiffres gardés pour plus tard, comme au-dessus
bro.guess(plus_tard.example(10))   # 6
bro.prove_it(plus_tard)
```

```
right 11,448 times out of 12,000: 95.4%
(always answering 1 would be right 11.1% of the time)
```

95,4 %, exactement comme avant. Pas un seul nombre n'a changé en route.

## Qu'y a-t-il dans le fichier ?

Un fichier, pour un ordinateur, c'est une longue file d'**octets** : des nombres entiers de 0 à 255. Python peut montrer les premiers :

```python
open("digits.smol", "rb").read(120)
```

```
b'0\x06\x00\x00\x00\x00\x00\x00{"layers.1.weights": {"dtype": "F32", "shape": [784, 128], "data_offsets": [0, 401408]}, "layers.1.biases": {"dt'
```

(`"rb"` veut dire « lire des octets ». `\x06`, c'est la façon dont Python écrit un octet qu'il ne peut pas montrer comme une lettre : ici, l'octet 6.)

Un fichier `.smol` a trois parties, l'une après l'autre :

1. **8 octets qui disent la longueur de la partie 2.** Ici : `0`, `\x06`, puis des zéros. L'octet `0` est le caractère « 0 », qui est l'octet 48. La longueur est donc 48 + 6 × 256 = **1 584** octets. (Comme lire « 48 » comme 4 dizaines et 8 unités, mais chaque place vaut 256 fois la précédente, et la plus petite vient en premier.)
2. **Une description, en mots** : 1 584 octets de texte. Pour chaque groupe de nombres : son nom (`layers.1.weights`), sa sorte (`F32`, des nombres de 32 bits), sa forme (`[784, 128]`), et où il se trouve dans la partie 3. Elle contient aussi la **recette** du cerveau : son nom, ce qu'il regarde, ses couches, ce qu'il répond, ses réglages, son historique et son journal.
3. **Les nombres eux-mêmes** : 101 770 nombres de 4 octets chacun, rangés l'un après l'autre, sans rien entre eux.

Pour ouvrir un cerveau, smolbrain lit la recette et construit un cerveau **vide** : un flatten, puis 128 neurones, puis 10 pour les réponses. Ensuite il y verse les nombres, aux places que dit la description. Un cerveau, c'est sa forme plus ses nombres : le fichier garde les deux.

## Un fichier qui ne mord pas

Beaucoup de bibliothèques Python gardent leurs cerveaux avec l'outil de Python lui-même, `pickle`. C'est pratique : il peut garder *n'importe quoi*. C'est bien le problème. Un fichier pickle peut contenir du **code**, et l'ouvrir lance ce code. Quelqu'un peut partager un « cerveau » qui, quand tu l'ouvres, lit tes fichiers ou installe quelque chose de méchant. Ça arrive vraiment : des cerveaux partagés en ligne ont été pris à le faire.

Un fichier `.smol` ne contient que deux choses : des nombres, et des mots. smolbrain lit les mots comme des mots, et les nombres comme des nombres. Rien dans le fichier n'est jamais lancé. Ouvrir un `.smol` d'un inconnu est aussi sûr qu'ouvrir une photo.

C'est aussi pour ça qu'un fichier `.smol` ne peut pas tout garder. Une couche que tu as écrite toi-même, c'est du code (chapitre 3) : elle ne peut pas aller dans un fichier. On y revient plus bas.

::: tip Un fichier `.smol` est un fichier safetensors
Le format d'un `.smol` n'est pas nouveau : c'est **safetensors**, créé par Hugging Face pour exactement cette raison, et utilisé pour la plupart des cerveaux partagés en ligne aujourd'hui. smolbrain ajoute seulement la recette et une empreinte dans la description. Donc d'autres outils peuvent ouvrir un `.smol` et y trouver ses nombres, et `sb.open_numbers` peut lire leurs fichiers aussi.
:::

## Combien il pèse ?

```python
bro.weigh()
```

```
brain "digits": 101,770 numbers
  in memory: 397.5 KB (4 bytes per number: float32)
  on disk:   399.1 KB (digits.smol)
```

D'où vient 101 770 ? Les 128 neurones ont chacun un poids pour chacun des 784 pixels, plus un biais : 784 × 128 + 128 = 100 480. Les 10 neurones de réponse ont chacun un poids pour chacun des 128 neurones, plus un biais : 128 × 10 + 10 = 1 290. Ensemble : 101 770.

Chaque nombre est un `float32` : 32 bits, donc 4 octets (*bytes* en anglais). 101 770 × 4 = 407 080 octets, soit 397,5 Ko (un kilo-octet, KB en anglais, fait 1 024 octets). Le fichier est un peu plus gros, à cause de sa description.

La taille d'un cerveau, c'est simple : **combien de nombres, fois les octets par nombre**. Un chatbot de 7 milliards de nombres, à 4 octets chacun, demande 28 milliards d'octets : 26 Go, plus que la plupart des portables. Au chapitre 9, on rendra les nombres plus petits, 2 octets ou même un demi-octet chacun, pour faire tenir de gros cerveaux dans de petits ordinateurs.

## Quand ça se passe mal

Une faute de frappe dans le nom :

```python
sb.open("digts.smol")
```

```
NotFoundError: there is no file "digts.smol". did you mean "digits.smol"?
  try: files are looked for from the folder /home/toi/projets
```

Un fichier abîmé en route (un téléchargement coupé au milieu, une mauvaise clé USB) :

```
BadFileError: "broken.smol" is damaged: its numbers don't match the fingerprint written when it was kept.
  try: get the file again, or keep the brain again with bro.keep()
```

Comment il le sait ? Quand il garde un cerveau, smolbrain calcule une **empreinte** des nombres (SHA-256, la même sorte que pour les téléchargements du chapitre 5) et l'écrit dans la description. Quand il ouvre le fichier, il recalcule l'empreinte. Si un seul bit a changé, les deux empreintes sont complètement différentes. Un cerveau abîmé ne répond pas n'importe quoi en silence : il refuse de s'ouvrir.

## Apprendre encore, plus tard

Un cerveau rouvert peut apprendre encore. Mais les données ne sont pas dans le fichier : seulement le cerveau. Redonne-lui les données :

```python
bro = sb.open("digits.smol")
bro.here_is_stuff(apprentissage)
bro.be_wrong_less(times=1)
```

```
round 1/1  wrong by 0.1437
```

```python
bro.history   # History(4 rounds: wrong by 0.2505 at first, 0.1437 at the end)
bro.keep("digits")
```

```
kept brain "digits" in digits.smol: 101,770 numbers, 399.2 KB.
```

L'historique a été gardé aussi : le cerveau sait qu'il a maintenant fait 4 tours. Et `why()` se souvient d'où il vient :

```python
bro.why()
```

```
brain "digits": what it decided, and why

- it looks at 28 x 28 images: the digits data says so.
- it answers one of 10 choices: the digits data says so.
- its last layer has 10 neurons without activation: that's what one of 10 choices needs.
- it's judged by surprise: the right judge for one of 10 choices.
- it learns like smart_steps: the default.
- it learns in bites of 32: 48,000 examples are more than 1,000, too many to learn from all at once.
- it trained 4 rounds: wrong by 0.2505 at first, 0.1437 at the end.
- on 12,000 examples, it was right 95.4% of the time.
- it was opened from digits.smol, kept with smolbrain 0.0.1.
```

La dernière ligne dit : « il a été rouvert depuis digits.smol, gardé avec smolbrain 0.0.1 ».

Garder à nouveau remplace l'ancien fichier. smolbrain écrit d'abord le nouveau fichier à côté de l'ancien, puis les échange : si ton ordinateur plante au milieu, l'ancien cerveau est toujours là, entier.

C'est comme ça qu'on fait les longs entraînements : entraîner un moment, garder, et repartir du fichier si quelque chose tourne mal. Son nom sérieux est un **checkpoint** (un point de sauvegarde), comme dans un jeu vidéo.

## Tes propres couches

Au chapitre 3, on a écrit un cerveau à la main :

```python
class XorBrain(sb.Layer):
    def __init__(self):
        self.hidden = sb.neurons(8, inputs=2)
        self.answer = sb.neurons(1, inputs=8, then=sb.squash01)

    def think(self, x):
        return self.answer(self.hidden(x))
```

`think`, c'est du code, donc un fichier ne peut pas le contenir. `bro.keep` le dit :

```
WrongThingError: bro.keep() knows smolbrain's own layers, not XorBrain: a file holds numbers and words, and XorBrain is code.
  try: sb.keep_numbers(bro, file) keeps only the numbers. next time, build the brain in code, then sb.open_numbers(bro, file)
```

Alors tu gardes le code dans ton fichier `.py`, comme d'habitude, et seulement les nombres dans un fichier `.smol` :

```python
sb.same_luck(0)
x = sb.numbers([[0, 0], [0, 1], [1, 0], [1, 1]])
cible = sb.numbers([[0], [1], [1], [0]])

brain = XorBrain()
sb.be_wrong_less(brain, x, cible, times=300, quiet=True)
sb.keep_numbers(brain, "xor")
```

```
kept the numbers of XorBrain in xor.smol: 33 numbers, 740 bytes.
```

Plus tard, construis un nouveau `XorBrain` : ses nombres sont au hasard, et ses réponses n'ont aucun sens. Puis verse-y les nombres gardés :

```python
neuf = XorBrain()
sb.open_numbers(neuf, "xor")
neuf(x)   # environ [[0.07], [0.94], [0.96], [0.04]]
```

Le XOR est de retour. Comment il sait où va chaque nombre ? Par son nom. `brain.what_it_knows()` (« ce qu'il sait ») liste chaque nombre d'une couche, nommé d'après l'endroit où il vit :

```python
list(brain.what_it_knows())   # ['hidden.weights', 'hidden.biases', 'answer.weights', 'answer.biases']
```

`sb.open_numbers` remet chaque nombre sous le même nom. C'est pour ça que le nouveau cerveau doit être construit pareil : si `hidden` avait 16 neurones au lieu de 8, les formes ne correspondraient pas, et smolbrain le dirait.

## Ce qui n'est pas gardé

- **Les données.** Un `.smol` contient un cerveau, pas ses exemples. Utilise `here_is_stuff` à nouveau pour apprendre encore.
- **Tes propres fonctions.** Un juge ou une façon d'apprendre que tu as écrits toi-même ne peuvent pas aller dans un fichier. `bro.keep` garde le reste, et te prévient avec un `NotKeptWarning` : après l'ouverture, rappelle `bro.judged_by(...)` avant d'apprendre encore.
- **Tes propres couches.** Voir au-dessus : `sb.keep_numbers` et `sb.open_numbers`.

::: tip Tu viens de PyTorch ou Keras ?
`bro.keep(fichier)` est `model.save(fichier)` (aussi `bro.save`), et `sb.open(fichier)` est `keras.models.load_model` (aussi `sb.load`). `bro.weigh()` est aussi `bro.size()`. Pour tes propres couches, `sb.keep_numbers(couche, fichier)` est `torch.save(model.state_dict(), fichier)` (aussi `sb.save_weights`), et `sb.open_numbers(couche, fichier)` est `model.load_state_dict(torch.load(fichier))` (aussi `sb.load_weights`). `couche.what_it_knows()` est le `state_dict()` (aussi `couche.state_dict`), et `couche.remember(...)` est `load_state_dict` (aussi `couche.load_state_dict`). Et les `.smol` sont des fichiers safetensors.
:::

::: warning `sb.open` n'est pas le `open` de Python
`sb.open("digits.smol")` ouvre un cerveau. Le `open("notes.txt")` de Python ouvre n'importe quel fichier, comme plus haut. Avec `import smolbrain as sb`, pas de confusion : l'un a `sb.` devant.
:::

## Sous le capot

Le code est à deux endroits :

- [`storage/serialization.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/storage/serialization.py) : le format du fichier, et rien d'autre. `write_smol` transforme chaque groupe de nombres en octets, écrit la description en JSON (la façon la plus courante d'écrire des données en texte), et ajoute l'empreinte. `read_smol` fait l'inverse, et vérifie tout ce qu'il peut : la longueur, la description, les formes, l'empreinte. Tout ce qui est bizarre donne une `BadFileError`, jamais un plantage au milieu de NumPy.
- [`brain/keeping.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/keeping.py) : la recette. Chaque sorte de couche devient quelques mots (`{"kind": "neurons", "count": 128, "then": "ignore_negatives"}`), et inversement. Les activations sont gardées par leur nom : seules celles de smolbrain peuvent être retrouvées.
- [`layers/base.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/base.py) : `what_it_knows()` parcourt les attributs d'une couche, comme `learnable()` au chapitre 2, et nomme chaque nombre d'après le chemin pour y arriver. Il trouve aussi les nombres qui ne sont pas appris par le blâme, comme les moyennes de `make_it_fair` : il faut les garder aussi. `remember()` (« se souvenir ») suit les mêmes chemins pour les remettre.

## À toi

**1.** Garde le cerveau des fleurs du chapitre 5 (`sb.make_it_fair()`, puis 16 neurones, 100 tours). Rouvre-le, et vérifie qu'il donne les mêmes devinettes sur les fleurs gardées pour plus tard. Puis pèse-le. Pourquoi le fichier est-il presque 8 fois plus gros que les nombres ?

::: details Réponse
```python
fleurs = sb.datasets.flowers()
sb.same_luck(0)
apprentissage, plus_tard = sb.split(fleurs, keep_for_later=0.2)
bro = sb.Brain("flowers")
bro.thinks_with(sb.make_it_fair(), 16)
bro.be_wrong_less(apprentissage, times=100, quiet=True)
bro.keep("flowers")

encore = sb.open("flowers")
encore.guess(plus_tard) == bro.guess(plus_tard)   # True
bro.weigh()
```

```
brain "flowers": 139 numbers
  in memory: 556 bytes (4 bytes per number: float32)
  on disk:   4.3 KB (flowers.smol)
```

139 nombres ne prennent que 556 octets. Mais la description a la même taille pour un petit cerveau que pour un gros : les noms et les formes des nombres, la recette, l'historique de 100 tours, le journal. Pour les fleurs, les mots pèsent plus lourd que les nombres. Pour les chiffres, ils font moins de 1 % du fichier. (Et 139, pas 131 comme le dit `show_me_inside` : `make_it_fair` garde une moyenne et un écart pour chacune des 4 colonnes. Ils ne sont pas appris par le blâme, mais ils sont gardés.)
:::

**2.** Lis toi-même la recette de `digits.smol`, avec Python seulement, sans smolbrain.

::: details Réponse
```python
import json

with open("digits.smol", "rb") as fichier:
    longueur = int.from_bytes(fichier.read(8), "little")
    description = json.loads(fichier.read(longueur))

recette = json.loads(description["__metadata__"]["smolbrain"])
recette["brain"]["layers"]    # [{'kind': 'flatten'}, {'kind': 'neurons', 'count': 128, 'then': 'ignore_negatives'}]
recette["brain"]["answers"]   # {'kind': 'one_of', 'choices': [10]}
recette["made_with"]          # 'smolbrain 0.0.1'
```

`int.from_bytes(..., "little")` lit la partie 1 : « little » veut dire que le plus petit octet vient en premier. Ensuite `json.loads` transforme la description en dictionnaires Python. Tout ce que dit un fichier de cerveau peut être lu par n'importe qui, en quelques lignes. C'est bon signe pour un format de fichier.
:::

**3.** Abîme un cerveau exprès : change un octet à la fin de `digits.smol` et ouvre-le. Puis change plutôt un octet dans la description. Que dit smolbrain à chaque fois ?

::: details Réponse
```python
octets = bytearray(open("digits.smol", "rb").read())
octets[-1] ^= 1   # inverse le dernier bit du dernier octet
open("broken.smol", "wb").write(octets)
sb.open("broken.smol")   # BadFileError: "broken.smol" is damaged: its numbers don't match the fingerprint...
```

Un bit sur plus de 3 millions, et l'empreinte ne correspond plus. Si tu changes plutôt un octet dans la description, ça dépend où : une description cassée donne `is not a .smol file`, une forme changée donne `the description of "..." doesn't match its numbers`. Et si tu changes l'empreinte elle-même ? Les nombres ne lui correspondent plus non plus. Impossible d'abîmer un `.smol` sans que smolbrain le remarque (sauf exprès, par quelqu'un qui recalcule l'empreinte : une empreinte attrape les accidents, pas les menteurs).
:::

## Récap

- `bro.keep("digits")` écrit le cerveau dans `digits.smol`. `sb.open("digits.smol")` le ramène, prêt à deviner ou à apprendre encore.
- Un `.smol`, c'est une description en mots (la recette, les noms et les formes des nombres) suivie des nombres bruts. C'est un fichier safetensors.
- Ouvrir un `.smol` ne lance jamais de code. Un fichier qui peut contenir du code, comme un pickle, peut contenir un piège.
- `bro.weigh()` : combien de nombres, et combien de place. Taille = nombres × octets par nombre.
- Les données et tes propres fonctions ne sont pas gardées. Pour tes propres couches : `sb.keep_numbers(couche, fichier)` et `sb.open_numbers(couche, fichier)`.

**Ensuite :** au chapitre 8, le cerveau apprend à **voir**. Au lieu de regarder 784 pixels un par un, il regarde de petits morceaux, comme un œil : des traits, des courbes, puis des formes.
