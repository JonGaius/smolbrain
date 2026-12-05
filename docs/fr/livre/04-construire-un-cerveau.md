# 4. Construire un cerveau

**Noms sérieux :** modèle, `nn.Module` / `Sequential` de Keras, classifieur MLP.

Au chapitre 3, un cerveau était une classe que tu écrivais toi-même : un `__init__` avec ses couches, un `think` qui les fait tourner, et une dernière couche qu'il fallait bien choisir. Combien de neurones ? Quelle activation ? Quel juge ? Une seule erreur, et le cerveau apprend mal, ou pas du tout.

`sb.Brain` règle les détails pour toi. La plupart du temps, tu n'as qu'une chose à dire : avec quoi le cerveau **réfléchit**.

**Tu vas apprendre :**

- comment construire et entraîner un cerveau en trois lignes ;
- ce que le cerveau devine tout seul, et comment le dire toi-même ;
- les sortes de réponses qu'un cerveau peut donner, et ce que chacune change ;
- comment regarder à l'intérieur d'un cerveau et compter ses nombres ;
- pourquoi un cerveau oublie parfois exprès.

## Trois lignes

Voici le cerveau du XOR des chapitres 2 et 3 :

```python
import smolbrain as sb

sb.same_luck(0)    # le même départ au hasard qu'ici
x = [[0, 0], [0, 1], [1, 0], [1, 1]]

bro = sb.Brain("xor")
bro.thinks_with(8)
bro.be_wrong_less(x, [0, 1, 1, 0], times=300)
```

```
brain "xor" looks at 2 columns and answers yes or no (guessed from the data)
round   1/300  wrong by 0.7002
round  30/300  wrong by 0.5606
...
round 300/300  wrong by 0.0189
```

Lis-le à voix haute : le cerveau (*brain*) appelé « xor » réfléchit avec (*thinks with*) 8 neurones, et apprend à se tromper moins. C'est tout.

Dans ce livre, la variable qui contient un cerveau s'appelle `bro` : c'est court, et c'est ton pote. Appelle le tien comme tu veux.

Et on lui demande :

```python
bro.guess(x)        # [False, True, True, False]
bro.guess([1, 0])   # True
```

`guess` (« deviner ») répond avec les mots du cerveau. Un cerveau oui/non dit `True` ou `False`, pas `0.9437`. Donne-lui un exemple, tu obtiens une réponse ; donne-lui une liste d'exemples, tu obtiens une liste de réponses.

## Ce que le cerveau a deviné

Regarde la première ligne affichée. Le cerveau devait répondre à deux questions que tu n'as pas posées, alors il les a **devinées à partir des données**, et il te dit ce qu'il a deviné (*guessed from the data*) :

- **qu'est-ce qu'il regarde ?** (*looks at*) Chaque exemple, c'est 2 nombres : 2 colonnes.
- **qu'est-ce qu'il répond ?** (*answers*) Les réponses ne sont que des 0 et des 1 : oui ou non.

Tu peux aussi le dire toi-même. Ce cerveau est exactement le même que le premier (mêmes nombres, mêmes résultats) :

```python
sb.same_luck(0)
bro = sb.Brain("xor")
bro.looks_at(sb.columns(2))
bro.thinks_with(sb.neurons(8))
bro.answers(sb.yes_or_no())
```

C'est la version longue. La courte, `thinks_with(8)`, est un raccourci pour `thinks_with(sb.neurons(8))`. Le dire toi-même sert quand le cerveau ne peut pas deviner, ou quand tu veux vérifier le cerveau avant qu'il voie des données. Regardons à l'intérieur (*show me inside*, « montre-moi l'intérieur ») :

```python
bro.show_me_inside()
```

```
brain "xor": looks at 2 columns, answers yes or no

     layer                                        gives  numbers
  1  neurons(8, inputs=2, then=ignore_negatives)  8           24
  2  neurons(1, inputs=8, then=squash01)          1            9

  33 numbers to learn, 132 bytes
  judged by yes_no_surprise, learns like smart_steps
```

Tu as demandé une couche, et il y en a deux. `answers(sb.yes_or_no())` a ajouté la dernière : 1 neurone avec `squash01`, pour une chance de « oui » entre 0 et 1. Il a aussi choisi le juge, `yes_no_surprise`, le bon pour les questions oui/non (chapitre 3).

La colonne « numbers » compte ce que chaque couche apprend : la première a 2 × 8 poids et 8 biais, donc 24. En tout, 33 nombres de 4 octets chacun.

Puis on l'entraîne avec `bro.be_wrong_less(x, [0, 1, 1, 0], times=300)`, comme avant : c'est le même `be_wrong_less` qu'au chapitre 3, en méthode du cerveau. (Les réponses peuvent être une simple liste comme `[0, 1, 1, 0]` : le cerveau en fait une réponse par ligne tout seul.)

## Qu'est-ce qu'il regarde ?

`looks_at` dit à quoi ressemble **un** exemple :

| Description | Raccourci | Un exemple, c'est | Forme |
|---|---|---|---|
| `sb.columns(8)` | `8` | une ligne de 8 nombres, comme une ligne d'un tableau | `(8,)` |
| `sb.image(28, 28)` | `(28, 28)` | une image en gris, 28 lignes de 28 pixels | `(28, 28)` |
| `sb.image(32, 32, colors=3)` | `(32, 32, 3)` | une image en couleurs (rouge, vert, bleu) | `(32, 32, 3)` |

Le texte viendra au chapitre 11, avec les cerveaux qui parlent.

Grâce à ça, le cerveau vérifie chaque exemple qu'il reçoit :

```python
bro.guess([1, 2, 3])
```

```
WrongShapeError: brain "xor" looks at 2 columns, but got one example of shape (3,), instead of (2,).
  try: check the example, or change bro.looks_at()
```

Sans `looks_at`, le cerveau le devine la première fois qu'il apprend, d'après la forme des exemples.

## Avec quoi est-ce qu'il réfléchit ?

`thinks_with` prend des couches, dans l'ordre : celles du chapitre 2. Un nombre est un raccourci pour autant de neurones :

```python
bro.thinks_with(16, 16)          # pareil que :
bro.thinks_with(sb.neurons(16), sb.neurons(16))
```

La forme longue sert quand tu veux autre chose que les réglages par défaut, comme `sb.neurons(16, then=sb.squash01)`.

L'appeler encore ajoute des couches après les premières. Un cerveau peut même ne réfléchir avec rien du tout : il n'a alors que sa couche de réponse.

Pour les images, souviens-toi que les neurones veulent une ligne de nombres par exemple : commence par `sb.flatten()`.

```python
chiffres = sb.Brain("digits")
chiffres.looks_at(sb.image(28, 28))
chiffres.thinks_with(sb.flatten(), 128)
chiffres.answers(sb.one_of(10))
```

## Qu'est-ce qu'il répond ?

C'est la question qui décide le plus. Chaque sorte de réponse choisit trois choses : la dernière couche, le juge, et la façon dont `guess` lit le résultat.

| Répond | Dernière couche | Juge | `guess` donne |
|---|---|---|---|
| `sb.yes_or_no()` (oui ou non) | 1 neurone, `squash01` | `yes_no_surprise` | `True` ou `False` |
| `sb.one_of(3)` (un parmi) | 3 neurones, sans activation | `surprise` | le choix : `0`, `1` ou `2` |
| `sb.one_of("chat", "chien")` | 2 neurones, sans activation | `surprise` | le nom : `"chat"` |
| `sb.some_of("chat", "chien")` (certains parmi) | 2 neurones, `squash01` | `yes_no_surprise` | les noms qui vont : `["chat", "chien"]` |
| `sb.a_number()` (un nombre) | 1 neurone, sans activation | `squared_error` | un nombre : `18.49` |

`some_of` sert aux questions avec plusieurs bonnes réponses à la fois : une photo peut montrer un chat *et* un chien. Chaque choix devient sa propre question oui/non.

Les noms ont un raccourci : `bro.answers("chat", "chien")` est `bro.answers(sb.one_of("chat", "chien"))`.

### Quand le cerveau devine

Sans `answers()`, le cerveau devine à partir des réponses avec lesquelles il apprend, et le dit :

| Les réponses sont | Le cerveau répond |
|---|---|
| des noms : `"chat"`, `"chien"`... | `one_of` ces noms, par ordre alphabétique |
| des listes de noms : `["chat", "chien"]`, `[]`... | `some_of` ces noms |
| que des 0 et des 1, ou `True` et `False` | `yes_or_no` |
| d'autres nombres : `1.5`, `32`, `-4`... | `a_number` |

Un cas est une vraie énigme : `[0, 1, 2, 3]`. Ce sont des choix (le chiffre 0, le chiffre 1...) ou des quantités (0 chat, 1 chat...) ? Le cerveau ne joue pas à pile ou face :

```
NoAnswerError: the answers are the whole numbers 0 to 3: choices, or amounts? the brain won't guess.
  try: bro.answers(sb.one_of(4)) for choices, or bro.answers(sb.a_number()) for amounts
```

(« Des choix, ou des quantités ? Le cerveau ne devinera pas. »)

### Exemple : trois zones, avec des noms

Tu te souviens des trois zones du chapitre 3 ? Avec `sb.Brain`, les zones peuvent avoir des noms, et les réponses aussi :

```python
import random
random.seed(0)

points, zones = [], []
for _ in range(300):
    x, y = random.uniform(-1, 1), random.uniform(-1, 1)
    points.append([x, y])
    zones.append("haut" if y > 0.3 else "gauche" if x < 0 else "droite")

sb.same_luck(0)
bro = sb.Brain("zones")
bro.thinks_with(16)
bro.answers("haut", "gauche", "droite")

bro.be_wrong_less(points, zones, times=100, bite_size=32)
```

```
round   1/100  wrong by 1.3371
...
round 100/100  wrong by 0.0283
```

Exactement les mêmes nombres qu'au chapitre 3 : c'est le même cerveau. Mais cette fois, pas de `then=None` à retenir, pas de juge à choisir, et les réponses sont des mots. (Sans `answers(...)`, le cerveau aurait deviné les noms aussi, par ordre alphabétique : droite, gauche, haut.)

```python
bro.guess([0.5, -0.5])                 # 'droite'
bro.guess([[0, 0.9], [-0.7, -0.2]])    # ['haut', 'gauche']
```

Et si une réponse ne fait pas partie des choix, le cerveau le dit :

```
BadDataError: "milieu" is not one of the choices.
  try: the choices are: haut, gauche, droite
```

### Exemple : une balle lancée

Tu lances une balle droit vers le haut. Après `t` secondes, elle est à `20t - 5t²` mètres de haut : elle monte, ralentit, et retombe. Un cerveau peut-il apprendre cette courbe rien qu'avec des exemples ?

```python
temps = [[t / 10] for t in range(41)]               # de 0 à 4 secondes
hauteurs = [20 * t - 5 * t * t for [t] in temps]

sb.same_luck(0)
balle = sb.Brain("ball")
balle.looks_at(1)
balle.thinks_with(16, 16)
balle.answers(sb.a_number())

balle.show_me_inside()
```

```
brain "ball": looks at 1 column, answers a number

     layer                                          gives  numbers
  1  neurons(16, inputs=1, then=ignore_negatives)   16          32
  2  neurons(16, inputs=16, then=ignore_negatives)  16         272
  3  neurons(1, inputs=16, then=None)               1           17

  321 numbers to learn, 1.3 KB
  judged by squared_error, learns like smart_steps
```

```python
balle.be_wrong_less(temps, hauteurs, times=200, bite_size=8)
```

```
round   1/200  wrong by 180.6457
round  20/200  wrong by 61.7529
...
round 200/200  wrong by 0.2875
```

```python
round(balle.guess([2.55]), 1)   # 18.4
```

Les exemples font 2.5, 2.6... donc 2.55 secondes est nouveau pour le cerveau. La bonne réponse est `20 × 2.55 - 5 × 2.55² = 18.49` : très proche. Le cerveau n'a jamais vu la formule. Il a trouvé la courbe à partir de 41 points.

## Choisir les réglages

Les options de `be_wrong_less` du chapitre 3 sont toujours là. Celles qu'on change à chaque entraînement restent dans l'appel :

```python
bro.be_wrong_less(x, reponses, times=50, step=0.001, carefully=True, bite_size=32, quiet=True)
```

Les autres décrivent comment le cerveau apprend, donc on les dit une fois, comme le reste du cerveau :

```python
bro.learns_like("plain_steps")      # au lieu de "smart_steps"
bro.calm_down(1.0)                  # limite le blâme (chapitre 3)
bro.slow_down_over_time()           # réduit les pas jusqu'à la fin
bro.stop_when_bored(patience=5)     # s'arrête après 5 tours sans progrès
```

Et le juge ? C'est `answers()` qui le choisit. Tu peux en choisir un autre avec `bro.judged_by(...)`, mais smolbrain refuse les juges qui n'ont pas de sens pour la réponse :

```python
bro = sb.Brain("zones")
bro.answers(sb.one_of("haut", "gauche", "droite"))
bro.judged_by("squared_error")
```

```
WrongJudgeError: squared_error can't judge a brain that answers one of: haut, gauche, droite.
  try: judged_by("surprise"), or leave judged_by() out: the brain picks the right judge itself
```

Chaque entraînement s'ajoute à `bro.history`, pour voir toute l'histoire, même sur plusieurs appels à `be_wrong_less`.

## Oublier exprès

Un cerveau avec beaucoup de nombres peut faire un truc agaçant : au lieu d'apprendre la règle, il **apprend les exemples par cœur**. Il est parfait sur les exemples qu'il a vus, et mauvais sur les nouveaux. Comme un élève qui a appris par cœur les réponses du contrôle de l'an dernier sans les comprendre.

Une astuce bizarre règle une bonne partie du problème : pendant l'apprentissage, on cache des neurones au hasard, des différents à chaque pas.

```python
bro = sb.Brain("forgetful")
bro.looks_at(2)
bro.thinks_with(16)
bro.forget_on_purpose(0.2)          # « oublie exprès » 20 % des neurones du dessus, au hasard
bro.answers(sb.yes_or_no())
```

Pourquoi ça marche ? Si n'importe quel neurone peut manquer, aucun neurone ne peut compter sur un autre pour retenir un détail. Le cerveau doit apprendre des choses sur lesquelles beaucoup de neurones sont d'accord : de vraies règles, pas les manies d'un exemple. (Son nom sérieux est *dropout*.)

Ça n'arrive **que pendant l'apprentissage**. Quand le cerveau répond, il utilise tous ses neurones, et la même question reçoit toujours la même réponse.

`forget_on_purpose` ajoute une couche comme les autres. Elle apparaît dans `show_me_inside()`, avec 0 nombre à apprendre :

```
     layer                                         gives  numbers
  1  neurons(16, inputs=2, then=ignore_negatives)  16          48
  2  forget_on_purpose(0.2)                        16           0
  3  neurons(1, inputs=16, then=squash01)          1           17
```

Pour voir si un cerveau a appris par cœur au lieu d'apprendre, il faut des exemples qu'il n'a jamais vus : c'est le chapitre 6.

## Quand ça se passe mal

smolbrain vérifie ce que tu lui donnes, et dit quoi essayer :

```python
bro = sb.Brain("xor")
bro.thinks_with(8)
bro.guess([0, 1])
```

```
NoAnswerError: brain "xor" knows how to look and think, but not what to answer.
  try: bro.answers(sb.one_of(10)), sb.yes_or_no() or sb.a_number()
```

(« Le cerveau sait regarder et réfléchir, mais pas quoi répondre. »)

```python
bro.thinks_with(sb.squash01)
```

```
WrongThingError: thinks_with() needs layers, got <function squash01 at 0x...>.
  try: activations go inside neurons: sb.neurons(16, then=sb.squash01)
```

`WrongThingError` veut dire « ce n'est pas la bonne sorte de chose » : une fonction au lieu d'une couche, un nombre au lieu de `sb.columns(...)`. Oublie les parenthèses, `bro.thinks_with(sb.Flatten)`, et il te dit d'écrire `sb.flatten(...)`.

::: tip Tu viens de Keras ou de PyTorch ?
`sb.Brain` s'appelle aussi `sb.Model`, `forget_on_purpose` est le dropout (`sb.Dropout`), `show_me_inside` est `summary()`, et `guess` est `predict`. `bro.be_wrong_less` est `fit`, avec la loss choisie d'après la sortie.
:::

## Sous le capot

Le code est dans [`src/smolbrain/brain/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/brain) :

- [`bro.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/bro.py) : `Brain`. C'est une `sb.Layer`, comme celles que tu as écrites au chapitre 3. Son `think` est une simple boucle :

  ```python
  for layer in [*self.layers, self.answer_layer]:
      x = layer(x)
  ```

  Et `bro.be_wrong_less(...)` appelle le `sb.be_wrong_less(bro, ...)` du chapitre 3, avec le juge de `answers()`. Rien de nouveau à apprendre : le cerveau assemble seulement ce que tu connais déjà.

- [`outputs.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/outputs.py) : une petite classe par sorte de réponse. Chacune connaît sa dernière couche, son juge, comment préparer les bonnes réponses (des noms en numéros de choix, une liste en colonne) et comment relire les sorties (`read`). Tout en bas, `answers_from_data` contient les règles pour deviner : quelques lignes lisibles.
- [`inputs.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/inputs.py) : `columns` et `image`. Ce sont juste une forme et sa description en mots.
- [`layers/structural.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/structural.py) : `forget_on_purpose`. Il multiplie par des 0 et des 1 au hasard, et grossit un peu les nombres gardés pour que le total reste à peu près le même. `be_wrong_less` allume `learning_mode()`, pour qu'il n'oublie que pendant l'apprentissage.

## À toi

**1.** Refais le convertisseur Celsius vers Fahrenheit du chapitre 3 (`F = 1.8 × C + 32`) avec `sb.Brain`. Combien de couches lui faut-il dans `thinks_with` ?

::: details Réponse
Aucune : la couche de réponse suffit, puisqu'un neurone sans activation calcule `poids × C + biais`. Et pas de `answers()` non plus : 32, 50, 68... sont des nombres, donc le cerveau devine `a_number`.

```python
sb.same_luck(0)
convertisseur = sb.Brain("converter")

convertisseur.be_wrong_less([[0], [10], [20], [30], [40]], [32, 50, 68, 86, 104],
                            times=2000, step=0.5, quiet=True)
convertisseur.guess([100])   # 212.0
```

`show_me_inside()` montre 2 nombres à apprendre : un poids et un biais.
:::

**2.** Change le cerveau du XOR pour qu'il réponde `"pareil"` ou `"différent"` au lieu de oui ou non. Qu'est-ce qui change dans `show_me_inside()` ?

::: details Réponse
```python
bro.answers("pareil", "différent")
bro.be_wrong_less(x, ["pareil", "différent", "différent", "pareil"], times=300)
bro.guess(x)   # ['pareil', 'différent', 'différent', 'pareil']
```

La dernière couche a maintenant 2 neurones sans activation (un score par choix) au lieu d'un seul avec `squash01`, donc 42 nombres au lieu de 33. Et le juge est `surprise` au lieu de `yes_no_surprise`.
:::

**3.** Sur le cerveau de l'exercice 2, essaie `bro.judged_by("yes_no_surprise")`. Que se passe-t-il, et pourquoi ?

::: details Réponse
`WrongJudgeError`. `yes_no_surprise` attend une chance de « oui » entre 0 et 1 par exemple. Ce cerveau donne deux scores bruts, un par choix : le juge ne les comprendrait pas. Pour un choix parmi plusieurs, le juge, c'est `surprise`.
:::

## Récap

- `sb.Brain("nom")`, `thinks_with(16)`, `be_wrong_less(x, y)` : un cerveau entier en trois lignes. Il devine ce qu'il regarde et ce qu'il répond à partir des données, et le dit.
- `looks_at`, `thinks_with` et `answers` le disent toi-même, avec des raccourcis : `looks_at(2)`, `thinks_with(16, 16)`, `answers("chat", "chien")`.
- `answers()` choisit la dernière couche, le juge, et les mots de `guess` : `yes_or_no`, `one_of`, `some_of`, `a_number`. Les choix peuvent avoir des noms.
- `show_me_inside()` montre les couches, combien de nombres chacune apprend, et la taille.
- `bro.be_wrong_less(entrees, reponses)` entraîne, `bro.guess(x)` répond.
- `forget_on_purpose(0.2)` cache des neurones au hasard pendant l'apprentissage, pour que le cerveau apprenne des règles plutôt que des exemples.

**Ensuite :** au [chapitre 5](./05-donnees), le cerveau apprend avec de vraies données : des tableaux, des fichiers, et des datasets à télécharger, avec `bro.here_is_stuff(...)`.
