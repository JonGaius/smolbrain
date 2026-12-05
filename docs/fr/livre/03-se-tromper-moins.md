# 3. Se tromper moins

**Noms sérieux :** fonction de perte (loss), descente de gradient, optimiseurs (SGD, Adam), boucle d'entraînement.

Au chapitre 2, apprendre le XOR demandait une boucle de 8 lignes : calculer la loss, trouver qui blâmer, faire un pas avec chaque nombre, oublier le blâme, recommencer. Tous les cerveaux que tu entraîneras feront tourner cette même boucle. Alors smolbrain la fait tourner pour toi.

**Tu vas apprendre :**

- comment entraîner n'importe quel cerveau en une ligne, avec `sb.be_wrong_less()` (« se tromper moins ») ;
- trois façons de mesurer « faux », et quand utiliser chacune ;
- deux façons de faire des pas, et pourquoi la maligne est celle par défaut ;
- ce que sont les bouchées (*batches*) et les tours (*epochs*) ;
- quoi faire quand l'apprentissage se passe mal.

## Une ligne au lieu de huit

D'abord, on met le cerveau d'un seul bloc. Au chapitre 2, tu as vu qu'une couche peut contenir d'autres couches. Un cerveau entier, c'est donc juste une couche :

```python
import smolbrain as sb

class CerveauXor(sb.Layer):
    def __init__(self):
        self.cachee = sb.neurons(8, inputs=2)
        self.reponse = sb.neurons(1, inputs=8, then=sb.squash01)

    def think(self, x):
        return self.reponse(self.cachee(x))
```

Maintenant, on l'entraîne :

```python
sb.same_luck(0)

x = sb.numbers([[0, 0], [0, 1], [1, 0], [1, 1]])
cible = sb.numbers([[0], [1], [1], [0]])

cerveau = CerveauXor()
historique = sb.be_wrong_less(cerveau, x, cible, times=300)
```

```
round   1/300  wrong by 0.2535
round  30/300  wrong by 0.1863
round  60/300  wrong by 0.1333
round  90/300  wrong by 0.0690
round 120/300  wrong by 0.0334
round 150/300  wrong by 0.0173
round 180/300  wrong by 0.0102
round 210/300  wrong by 0.0068
round 240/300  wrong by 0.0048
round 270/300  wrong by 0.0036
round 300/300  wrong by 0.0028
```

```python
cerveau(x)   # environ [[0.07], [0.94], [0.96], [0.04]]
```

Appris. `be_wrong_less` fait tourner la boucle du chapitre 2 : deviner, juger, blâmer, faire un pas. `times=300` veut dire 300 **tours** (*rounds*) : à chaque tour, le cerveau voit tous les exemples une fois. (Ailleurs, on appelle les tours des *epochs*.) « wrong by » veut dire « faux de ».

Elle renvoie un `History` (un historique) : la loss de chaque tour.

```python
historique          # History(300 rounds: wrong by 0.2535 at first, 0.0028 at the end)
historique.losses   # [0.2535, ..., 0.0028]
```

`cerveau` peut être n'importe quelle `sb.Layer`, d'un simple `sb.neurons(...)` à un cerveau fait de plein de couches. Les entrées et les réponses peuvent être des `Numbers` ou de simples listes Python.

## Faux comment ? Les juges

La loss est calculée par un **juge** (*judge*). Jusqu'ici, on n'en a utilisé qu'un : l'erreur au carré. Il en existe de meilleurs, selon ce que le cerveau répond.

### Un nombre : `squared_error`

Pour les réponses qui sont des nombres (un prix, une température) : la moyenne de `(devinette - réponse)²`. Le carré fait coûter les grosses erreurs bien plus cher que les petites : se tromper de 2 coûte 4, se tromper de 10 coûte 100.

C'est le juge par défaut : `judged_by="squared_error"` (« jugé par l'erreur au carré »).

### Un choix parmi plusieurs : `surprise`

Pour les questions « lequel ? » (quel chiffre est-ce ? quel animal ?), le cerveau donne un score par choix, et `into_percentages` transforme les scores en parts. Un bon juge devrait se demander : **combien le cerveau a-t-il misé sur la bonne réponse ?**

C'est `surprise` : à quel point le cerveau est surpris quand on lui dit la bonne réponse.

| Part donnée à la bonne réponse | Surprise |
|---|---|
| 90 % | 0.105 |
| 50 % | 0.693 |
| 10 % | 2.303 |
| 1 % | 4.605 |

Un cerveau qui avait donné 90 % à la bonne réponse est à peine surpris. Celui qui lui avait donné 1 % tombe des nues, et ça coûte cher. **Se tromper avec assurance, c'est le pire que puisse faire un cerveau**, et `surprise` le punit le plus.

Le nom sérieux de `surprise` est *cross-entropy* (entropie croisée). En théorie de l'information, elle mesure littéralement la surprise.

```python
scores = sb.numbers([[2.0, 1.0, 0.1]])     # les scores du cerveau pour 3 choix
sb.surprise(scores, sb.numbers([0]))       # bonne réponse : le choix 0 → 0.417
sb.surprise(scores, sb.numbers([2]))       # bonne réponse : le choix 2 → 2.317
```

Deux choses à savoir :

- les réponses sont des **numéros de choix** : 0, 1, 2... un par exemple ;
- `surprise` prend les **scores bruts** : la dernière couche a besoin de `then=None`, et `surprise` applique `into_percentages` elle-même.

### Oui ou non : `yes_no_surprise`

La même idée, pour les réponses oui/non. Le cerveau donne sa chance de « oui » (avec `squash01`), et les réponses valent 1 pour oui, 0 pour non. Le XOR est une question oui/non, donc c'est un meilleur juge pour lui :

```python
sb.be_wrong_less(cerveau, x, cible, times=300, judged_by="yes_no_surprise")
```

## Faire des pas

Une fois que chaque nombre connaît son blâme, il doit bouger. De combien, et dans quelle direction ?

### Les pas simples

La méthode des chapitres 1 et 2 : `nombre -= pas × blâme`. Simple et prévisible. Son nom sérieux est SGD (*stochastic gradient descent*, descente de gradient stochastique).

```python
sb.be_wrong_less(cerveau, x, cible, learns_like="plain_steps")
```

`learns_like` veut dire « apprend comme », et `plain_steps` « des pas simples ».

### Les pas malins (par défaut)

Les pas simples ont deux faiblesses :

- **Ils restent coincés sur les bosses.** Si le blâme tremble d'un pas à l'autre, les pas tremblent aussi et n'avancent pas. Les pas malins gardent une partie de la direction d'avant, comme une **bille qui dévale une pente** : les petites bosses ne l'arrêtent pas. On appelle ça le *momentum* (l'élan).
- **La même taille de pas pour tout le monde.** Certains nombres ont un blâme qui saute dans tous les sens, d'autres un petit blâme régulier. Les pas malins donnent à **chaque nombre sa propre taille de pas** : plus petite là où le blâme saute, plus grande là où il est régulier.

Cette méthode s'appelle *Adam*, et c'est celle par défaut : `learns_like="smart_steps"` (« des pas malins »).

Voici la différence sur le XOR, après 300 tours chacun (la dernière colonne mesure les quatre avec la même erreur au carré, pour pouvoir les comparer) :

| Pas | Juge | Réponses pour les 4 exemples | Erreur au carré |
|---|---|---|---|
| simples | squared_error | 0.38, 0.47, 0.86, 0.38 | 0.1464 |
| simples | yes_no_surprise | 0.23, 0.81, 0.95, 0.24 | 0.0371 |
| malins | squared_error | 0.07, 0.94, 0.96, 0.04 | 0.0028 |
| malins | yes_no_surprise | 0.03, 0.98, 0.99, 0.01 | 0.0004 |

Les pas simples avec l'erreur au carré n'ont même pas encore compris le premier exemple. Les pas malins avec le bon juge sont presque parfaits.

### La taille des pas

Chaque méthode a une **taille de pas** (le *learning rate*, taux d'apprentissage) : 0.01 pour les pas malins, 0.1 pour les pas simples. Tu peux la changer :

```python
sb.be_wrong_less(cerveau, x, cible, step=0.05)        # une taille de pas précise
sb.be_wrong_less(cerveau, x, cible, carefully=True)   # « prudemment » : la taille habituelle divisée par 10
```

## Bouchées et tours

Jusqu'ici, chaque pas utilisait tous les exemples d'un coup. Avec 4 exemples, ça va. Avec 60 000 images, un seul pas prendrait une éternité, et ne tiendrait peut-être même pas en mémoire.

Alors on découpe les exemples en **bouchées** (*bites*, les *batches*), et le cerveau fait un pas par bouchée :

```python
sb.be_wrong_less(cerveau, points, zones, times=100, bite_size=32)
```

Avec 300 exemples et des bouchées de 32, chaque tour fait 10 pas au lieu d'un. Les exemples sont **mélangés** à chaque tour, donc les bouchées ne sont jamais les mêmes. Ce petit peu de hasard aide aussi le cerveau à ne pas rester coincé.

## Exemple : trois zones

Entraînons un cerveau qui répond « un choix parmi plusieurs ». Des points sont éparpillés dans un carré, découpé en trois zones : la bande du haut, le bas à gauche et le bas à droite.

```python
import random
random.seed(0)

points, zones = [], []
for _ in range(300):
    x, y = random.uniform(-1, 1), random.uniform(-1, 1)
    points.append([x, y])
    if y > 0.3:
        zones.append(0)      # en haut
    elif x < 0:
        zones.append(1)      # en bas à gauche
    else:
        zones.append(2)      # en bas à droite
```

Le cerveau donne un score par zone, donc sa dernière couche a 3 neurones et pas d'activation :

```python
class CerveauZones(sb.Layer):
    def __init__(self):
        self.cachee = sb.neurons(16, inputs=2)
        self.scores = sb.neurons(3, inputs=16, then=None)

    def think(self, x):
        return self.scores(self.cachee(x))

sb.same_luck(0)
cerveau = CerveauZones()
sb.be_wrong_less(cerveau, points, zones, times=100, judged_by="surprise", bite_size=32)
```

```
round   1/100  wrong by 1.3371
round  10/100  wrong by 0.1423
round  20/100  wrong by 0.0958
...
round 100/100  wrong by 0.0283
```

Combien en trouve-t-il ? On transforme les scores en parts, et on prend la plus grosse part pour chaque point :

```python
devinettes = sb.into_percentages(cerveau(sb.numbers(points))).tolist()
justes = sum(d.index(max(d)) == z for d, z in zip(devinettes, zones))
print(f"{justes} justes sur {len(zones)}")   # 300 justes sur 300
```

Et un point pile au bord de la zone du haut, `[0.05, 0.3]`, reçoit `[0.95, 0.02, 0.03]` : « en haut, sûrement ». Le chapitre 6 te donnera `bro.prove_it()` pour faire ce comptage à ta place.

## Quand l'apprentissage se passe mal

### Les nombres explosent

Apprenons à un seul neurone à calculer `2x + 1`, avec des pas simples trop grands :

```python
entrees = sb.numbers([[1.0], [2.0], [3.0], [4.0]])
reponses = entrees * 2 + 1

ligne = sb.neurons(1, inputs=1, then=None)
sb.be_wrong_less(ligne, entrees, reponses, times=100, learns_like="plain_steps", step=0.5)
```

```
round   1/100  wrong by 35.0138
round  10/100  wrong by 1.37e+17
round  20/100  wrong by 2.91e+34
GaveUpError: the numbers exploded at round 23: the loss became inf.
  try: carefully=True, a smaller step=, or calm_down=1.0
```

Chaque pas saute par-dessus la réponse et atterrit plus loin qu'avant, jusqu'à ce que les nombres deviennent trop grands pour l'ordinateur (`inf`, l'infini). smolbrain s'arrête (*GaveUpError* : « erreur, j'abandonne ») et te dit quoi essayer. Les deux conseils marchent :

- `carefully=True` (pas de 0.05) : le neurone trouve `2.03 × x + 0.92`. Proche de `2x + 1`.
- `calm_down=1.0` (« calme-toi ») : avant chaque pas, si le blâme est plus grand que 1, il est ramené à 1. La direction reste la même, seul le pas rapetisse. Un mauvais pas ne peut plus tout faire dérailler. (Son nom sérieux est *gradient clipping*.)

### Il n'apprend pas

Tu te souviens du neurone tout seul qui n'arrivait pas à apprendre le XOR ? smolbrain le remarque :

```
NotLearningWarning: wrong by about the same amount after 100 rounds (0.2505 at first, 0.2500 at the end).
  try: a bigger brain, a bigger step=, or more rounds
```

(« Faux d'à peu près autant après 100 tours. Essaie : un plus gros cerveau, un plus grand pas, ou plus de tours. ») Et si le cerveau se trompe *de plus en plus*, l'alerte dit que ses pas sont sans doute trop grands.

### Il est coincé : s'arrêter quand on s'ennuie

Pourquoi continuer si rien ne s'améliore ? `stop_when_bored=10` (« arrête quand tu t'ennuies ») s'arrête si la loss ne s'est pas améliorée pendant 10 tours d'affilée (d'au moins 0,1 %) :

```python
neurone = sb.neurons(1, inputs=2, then=sb.squash01)
sb.be_wrong_less(neurone, x, cible, times=1000, stop_when_bored=10)
```

```
round    1/1000  wrong by 0.2505
bored: no progress for 10 rounds. stopped at round 15.
```

15 tours au lieu de 1000. (Son nom sérieux est *early stopping*, l'arrêt anticipé.)

### Ralentir avec le temps

Les grands pas sont parfaits au début, quand le cerveau est loin d'être bon. Vers la fin, ils sautent sans arrêt par-dessus le meilleur endroit. `slow_down_over_time=True` (« ralentir avec le temps ») réduit la taille des pas en suivant une courbe douce, de sa valeur de départ jusqu'à presque 0 au dernier tour.

## Toutes les options

| Option | Ce qu'elle fait | Par défaut |
|---|---|---|
| `times` | combien de tours | 10 |
| `judged_by` | `"squared_error"`, `"surprise"`, `"yes_no_surprise"` | `"squared_error"` |
| `learns_like` | `"smart_steps"` (Adam), `"plain_steps"` (SGD), `"adamw"` | `"smart_steps"` |
| `step` | la taille des pas | 0.01 (malins), 0.1 (simples) |
| `carefully` | divise la taille des pas par 10 | non |
| `bite_size` | exemples par pas | tous |
| `calm_down` | limite sur la taille du blâme | non |
| `slow_down_over_time` | réduit la taille des pas jusqu'à la fin | non |
| `stop_when_bored` | s'arrête après tant de tours sans progrès | non |
| `quiet` | n'affiche pas la progression | non |

Pour mesurer à quel point un cerveau se trompe sans l'entraîner : `sb.how_wrong(cerveau, entrees, reponses)`.

::: tip Tu viens de PyTorch ?
`be_wrong_less` s'appelle aussi `train`, `surprise` est `cross_entropy`, `yes_no_surprise` est `binary_cross_entropy`, `squared_error` est `mse`, `SmartSteps` est `Adam`, `PlainSteps` est `SGD`, et `calm_down` est `clip_gradients`.
:::

## Sous le capot

Le code est dans [`src/smolbrain/training/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/training) :

- [`trainer.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/trainer.py) : `be_wrong_less`. Enlève les options et les vérifications, et voici son cœur. C'est la boucle du chapitre 2 :

  ```python
  for round_number in range(times):
      for rows in bites:                       # tous les exemples, ou des bouchées mélangées
          loss = judge(brain(x), y)            # 1. deviner et juger
          optimizer.forget_blame()
          loss.find_who_to_blame()             # 2. blâmer
          optimizer.take_step()                # 3. faire un pas
  ```

- [`losses.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/losses.py) : les juges. `surprise` calcule directement le logarithme des parts, d'une façon qui ne déborde jamais, au lieu d'appeler `into_percentages` puis `log`.
- [`optimizers.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/optimizers.py) : `PlainSteps` et `SmartSteps`. Les pas malins tiennent deux moyennes glissantes par nombre : sa direction (la bille qui roule) et à quel point son blâme saute. Le pas, c'est la direction divisée par les sauts.
- [`callbacks.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/callbacks.py) : `calm_down`.

## À toi

**1.** Entraîne `CerveauXor` avec `judged_by="yes_no_surprise"` au lieu du juge par défaut. Le résultat est-il meilleur ?

::: details Réponse
Oui. Après 300 tours, les réponses sont environ `[0.03, 0.98, 0.99, 0.01]` au lieu de `[0.07, 0.94, 0.96, 0.04]`. Pour une question oui/non, le juge oui/non donne un blâme plus clair. (Les losses affichées sont plus grandes, mais c'est une autre échelle : on ne peut pas comparer directement la surprise et l'erreur au carré.)
:::

**2.** Dans l'exemple des trois zones, enlève `bite_size=32`. Combien de points le cerveau trouve-t-il après 100 tours ?

::: details Réponse
291 sur 300. Sans bouchées, chaque tour ne fait qu'un pas : 100 pas en tout au lieu d'environ 1000. Les bouchées donnent beaucoup plus de pas pour la même quantité de données.
:::

**3.** Apprends à `sb.neurons(1, inputs=1, then=None)` à convertir des degrés Celsius en Fahrenheit (`F = 1.8 × C + 32`), avec les températures `[[0], [10], [20], [30], [40]]`. De quelles options as-tu besoin ?

::: details Réponse
```python
celsius = sb.numbers([[0.0], [10.0], [20.0], [30.0], [40.0]])
fahrenheit = celsius * 1.8 + 32

sb.same_luck(0)
convertisseur = sb.neurons(1, inputs=1, then=None)
sb.be_wrong_less(convertisseur, celsius, fahrenheit, times=2000, step=0.5, quiet=True)

convertisseur.weights, convertisseur.biases   # 1.8 et 32
```
Les réponses sont grandes (jusqu'à 104), donc les pas par défaut de 0.01 sont bien trop petits : il faudrait une éternité pour monter jusqu'à 32. Un plus grand `step` aide. Avec des pas simples, un grand pas exploserait au contraire : essaie, et regarde `GaveUpError` apparaître.
:::

## Récap

- `sb.be_wrong_less(cerveau, entrees, reponses, times=...)` fait tourner toute la boucle d'apprentissage et renvoie un `History`.
- Les **juges** mesurent le faux : `squared_error` pour les nombres, `surprise` pour un choix parmi plusieurs, `yes_no_surprise` pour oui/non.
- Les **pas malins** (Adam) roulent comme une bille et donnent à chaque nombre sa propre taille de pas. Ce sont ceux par défaut.
- Les **bouchées** découpent les données, avec un pas par bouchée, mélangées à chaque tour.
- Quand ça se passe mal : `carefully=True`, `calm_down=1.0`, `stop_when_bored=10`, `slow_down_over_time=True`.

**Ensuite :** au [chapitre 4](./04-construire-un-cerveau), `sb.Brain` construit le cerveau pour toi, choisit le bon juge, et se lit comme un livre : `bro.looks_at(...)`, `bro.thinks_with(...)`, `bro.answers(...)`.
