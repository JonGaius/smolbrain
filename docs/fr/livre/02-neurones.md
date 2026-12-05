# 2. Les briques : neurones et couches

**Noms sérieux :** réseau de neurones, **perceptron multicouche (MLP)**, couches denses (fully connected), fonctions d'activation (ReLU, sigmoïde).

Au chapitre 1, un seul nombre a appris à donner la bonne réponse. Un vrai cerveau est fait de milliers de ces nombres, organisés en **neurones**, empilés en **couches**. Ce chapitre les construit.

**Tu vas apprendre :**

- ce que calcule un neurone (c'est plus simple qu'il n'y paraît) ;
- comment une couche fait tourner plein de neurones à la fois avec un seul `@` ;
- pourquoi chaque couche a besoin d'un « coude », qu'on appelle une **activation** ;
- comment créer ta propre couche ;
- comment deux couches résolvent un problème qu'un seul neurone ne peut pas résoudre.

## Un neurone

Imagine que tu décides d'aller te promener. Tu regardes quelques éléments (est-ce qu'il fait beau ? est-ce qu'il fait froid ?), certains comptent plus que d'autres pour toi, et tu as ton humeur du jour par-dessus. Puis tu décides.

Un neurone fait exactement ça, avec des nombres :

1. il multiplie chaque entrée par un **poids** : à quel point cette entrée compte pour lui ;
2. il additionne tout, plus un **biais** : son avis de départ à lui ;
3. il fait passer le résultat dans une **activation**, qui décide à quel point réagir.

```python
import smolbrain as sb

entrees = sb.numbers([2.0, 3.0])
poids = sb.numbers([0.5, -1.0])
biais = 1.0

total = (entrees * poids).sum() + biais   # 2×0.5 + 3×(-1) + 1 = -1
sb.ignore_negatives(total)                # numbers(0.)
```

Le total vaut `-1`. `ignore_negatives` (« ignorer les négatifs ») remplace les nombres négatifs par 0, donc ce neurone reste muet. Avec les entrées `[4, 1]`, le total vaut `2` et le neurone répond `2`.

Les poids et le biais sont ce que le neurone **apprend**. L'activation, elle, ne change pas.

## Une couche : plein de neurones à la fois

Une couche, c'est un groupe de neurones qui regardent tous les mêmes entrées. Chaque neurone a ses propres poids, donc chacun remarque quelque chose de différent.

Calculer les neurones un par un serait lent. À la place, tous les poids vont dans une seule grille, et **une seule multiplication de matrices calcule tous les neurones pour tous les exemples d'un coup** :

```
   x        @   poids        +  biais     →   résultat
(exemples,     (entrées,       (neurones,)    (exemples,
 entrées)       neurones)                      neurones)
```

C'est `sb.neurons` (« des neurones ») :

```python
couche = sb.neurons(3, inputs=2)   # 3 neurones, qui regardent chacun 2 entrées

couche.weights.shape   # (2, 3) : une colonne de poids par neurone
couche.biases.shape    # (3,) : un biais par neurone

x = sb.numbers([[0, 0],
                [0, 1],
                [1, 0],
                [1, 1]])           # 4 exemples, 2 entrées chacun

couche(x).shape        # (4, 3) : 3 réponses pour chacun des 4 exemples
```

Tu peux ne pas donner `inputs` : la couche découvre alors le nombre d'entrées la première fois qu'elle voit des données.

```python
couche = sb.neurons(3)    # pas encore de poids
couche(x)                 # maintenant elle sait : 2 entrées, donc des poids de forme (2, 3)
```

## Pourquoi un coude ?

Pourquoi ne pas sauter l'activation et garder simplement la somme ?

Parce qu'une somme de sommes reste une somme. Deux couches sans activation :

```
(x @ W1 + b1) @ W2 + b2   =   x @ (W1 @ W2) + (b1 @ W2 + b2)
```

C'est une seule couche déguisée. Sans coude, cent couches ne pourraient rien apprendre de plus qu'une seule. **C'est l'activation qui rend la profondeur utile.** Tu le verras échouer pour de vrai à la fin de ce chapitre.

smolbrain a cinq activations. Voici ce que chacune fait aux mêmes cinq nombres :

| Activation | -2 | -0.5 | 0 | 0.5 | 2 | Sert à |
|---|---|---|---|---|---|---|
| `ignore_negatives` (« ignorer les négatifs ») | 0 | 0 | 0 | 0.5 | 2 | presque tout (par défaut) |
| `smooth_ignore_negatives` (« en douceur ») | -0.05 | -0.15 | 0 | 0.35 | 1.95 | les modèles de langage |
| `squash01` (« écraser entre 0 et 1 ») | 0.12 | 0.38 | 0.5 | 0.62 | 0.88 | les réponses oui/non |
| `squash_both_ways` (« écraser des deux côtés ») | -0.96 | -0.46 | 0 | 0.46 | 0.96 | les anciens réseaux |

La cinquième, `into_percentages` (« en pourcentages »), travaille sur toute une ligne de scores à la fois. Elle les transforme en parts qui font 1 au total, et le plus gros score reçoit la plus grosse part :

```python
sb.into_percentages(sb.numbers([2.0, 1.0, 0.1]))
# numbers([0.659 , 0.2424, 0.0986])   environ 66 %, 24 % et 10 %
```

C'est comme ça qu'un cerveau choisit une réponse parmi plusieurs, par exemple « quel chiffre est-ce ? ».

`sb.neurons` utilise `ignore_negatives`, sauf si tu demandes autre chose :

```python
sb.neurons(8)                      # then=ignore_negatives
sb.neurons(1, then=sb.squash01)    # une réponse oui/non
sb.neurons(4, then=None)           # pas de coude du tout
```

## D'où partent les poids

Quand une couche est créée, ses poids sont **aléatoires**. S'ils partaient tous égaux, chaque neurone calculerait la même chose, recevrait le même blâme et changerait de la même façon : ils resteraient des clones pour toujours. Le hasard permet à chaque neurone de devenir différent.

Les poids aléatoires sont aussi réduits quand il y a beaucoup d'entrées (multipliés par `√(2 / entrées)`), pour qu'additionner des centaines d'entrées ne donne pas des nombres énormes. Cette astuce s'appelle l'*initialisation de He*.

Le hasard veut aussi dire que chaque lancement est un peu différent. Pour obtenir exactement les mêmes nombres à chaque fois, comme ceux de ce livre, fixe la chance d'abord :

```python
sb.same_luck(0)   # « même chance »
```

## Ta propre couche

N'importe quelle couche est une classe avec une méthode, `think` (« réfléchir ») :

```python
class Doubleur(sb.Layer):
    def think(self, x):
        return x * 2

double = Doubleur()
double(sb.numbers([1.0, 2.0]))   # numbers([2., 4.])
```

Si ta couche a des nombres à apprendre, crée-les avec `blame_me=True`. smolbrain les trouve tout seul :

```python
class Echelle(sb.Layer):
    def __init__(self):
        self.facteur = sb.numbers(1.0, blame_me=True)

    def think(self, x):
        return x * self.facteur

Echelle().learnable()    # [numbers(1., blame_me=True)]
```

`learnable()` (« ce qui peut apprendre ») cherche dans la couche les nombres créés avec `blame_me=True`, y compris dans les autres couches qu'elle contient. `forget_blame()` efface leur blâme à tous d'un coup.

::: tip Tu viens de PyTorch ?
`think` s'appelle aussi `forward`, `learnable()` s'appelle aussi `parameters()`, et `sb.neurons` construit un `sb.Dense` (aussi appelé `sb.Linear`).
:::

## Tout assembler : le XOR

Voici un petit problème célèbre. Deux entrées, qui valent chacune 0 ou 1. La réponse est 1 quand **exactement une** des deux vaut 1 :

| Entrée A | Entrée B | Réponse |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

Ça s'appelle XOR (« ou exclusif »). Ça a l'air facile. Ça ne l'est pas, pour un seul neurone.

### Un seul neurone échoue

```python
sb.same_luck(0)

x = sb.numbers([[0, 0], [0, 1], [1, 0], [1, 1]])
cible = sb.numbers([[0], [1], [1], [0]])

neurone = sb.neurons(1, inputs=2, then=sb.squash01)

for etape in range(1000):
    loss = ((neurone(x) - cible) ** 2).mean()
    loss.find_who_to_blame()
    for nombre in neurone.learnable():
        nombre.data -= 1.0 * nombre.blame
    neurone.forget_blame()

neurone(x)   # [[0.5], [0.5], [0.5], [0.5]]
```

Après 1000 étapes, le neurone répond 0.5 pour tout : « aucune idée ». Ce n'est pas un bug. Un neurone ne peut tracer qu'**une seule ligne droite** entre « oui » et « non », et aucune ligne droite ne sépare les deux 1 des deux 0 du tableau. Alors il se rabat sur la réponse la plus prudente.

### Deux couches réussissent

Ajoute une couche cachée de 8 neurones devant :

```python
sb.same_luck(0)

cachee = sb.neurons(8, inputs=2)
reponse = sb.neurons(1, inputs=8, then=sb.squash01)

for etape in range(1000):
    loss = ((reponse(cachee(x)) - cible) ** 2).mean()
    loss.find_who_to_blame()
    for nombre in cachee.learnable() + reponse.learnable():
        nombre.data -= 1.0 * nombre.blame
    cachee.forget_blame()
    reponse.forget_blame()

reponse(cachee(x))   # [[0.03], [0.98], [0.99], [0.03]]
```

Résolu. La loss chute vite :

| Étape | Loss |
|---|---|
| 0 | 0.2535 |
| 100 | 0.0148 |
| 300 | 0.0025 |
| 999 | 0.0005 |

Chaque neurone caché trace sa propre ligne. Le neurone de réponse les combine en une forme qu'aucune ligne seule ne pourrait tracer. **C'est toute la puissance des couches.**

Remarque que la boucle d'apprentissage est la même qu'au chapitre 1, avec juste plus de nombres à mettre à jour. Et remarque à quel point elle est répétitive : calculer la loss, trouver qui blâmer, faire un pas pour chaque nombre, oublier le blâme. Le chapitre 3 réunit tout ça en une seule ligne.

## Sous le capot

Le nouveau code se trouve dans [`src/smolbrain/layers/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/layers) :

- [`activations.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/activations.py) : chaque activation fait quelques lignes, construites uniquement avec les opérations du chapitre 1. L'autograd sait donc déjà faire passer le blâme à travers elles, sans nouvelle règle. Voici l'activation la plus utilisée du deep learning :

  ```python
  def ignore_negatives(x):
      return x * (x > 0) + 0.0
  ```

  `x > 0` donne 1 là où `x` est positif, et 0 ailleurs. Multiplier garde les positifs et met le reste à zéro. (Le `+ 0.0` sert juste à transformer « -0.0 » en un simple 0.)

- [`dense.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/dense.py) : `sb.neurons`. Son cœur tient en une ligne, `x @ self.weights + self.biases`, suivie de l'activation.
- [`base.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/base.py) : `sb.Layer`, avec `learnable()` et `forget_blame()`.

Pour les construire, les `Numbers` du chapitre 1 ont gagné trois opérations :

- les **comparaisons** (`x > 0`, `x <= y`...) donnent des 1 et des 0. Elles ne renvoient jamais de blâme : bouger un nombre d'un tout petit peu ne change pas une réponse oui/non.
- **`x.tanh()`** écrase entre -1 et 1. `squash01` est construit avec, parce que `tanh` ne déborde jamais, même sur des nombres énormes.
- **`x.max()`** trouve le plus grand nombre. Seul le gagnant est blâmé. `into_percentages` s'en sert pour garder ses nombres petits.

## À toi

**1.** Avec le neurone du début du chapitre (poids `[0.5, -1]`, biais `1`), que répond-il pour les entrées `[1, 1]` ?

::: details Réponse
`1×0.5 + 1×(-1) + 1 = 0.5`. C'est positif, donc `ignore_negatives` le garde : la réponse est `0.5`.
:::

**2.** Dans le code du XOR à deux couches, remplace `sb.neurons(8, inputs=2)` par `sb.neurons(8, inputs=2, then=None)`. Que se passe-t-il ?

::: details Réponse
Le réseau répond de nouveau 0.5 partout, exactement comme le neurone seul. Sans son coude, la couche cachée et la couche de réponse se fondent en une seule ligne droite, comme expliqué dans « Pourquoi un coude ? ».
:::

**3.** Essaie maintenant `then=sb.squash_both_ways` pour la couche cachée. Est-ce qu'il apprend encore le XOR ?

::: details Réponse
Oui : `[[0.01], [0.97], [0.98], [0.03]]`. N'importe quel coude marche. `ignore_negatives` est le choix par défaut parce que c'est le plus simple et le plus rapide.
:::

**4.** Prends la couche `Echelle` de ce chapitre et apprends-lui à tripler son entrée : trouve le facteur pour que `Echelle()(sb.numbers([2.0]))` donne `6`.

::: details Réponse
```python
echelle = Echelle()
x, cible = sb.numbers([2.0]), sb.numbers([6.0])

for etape in range(50):
    loss = ((echelle(x) - cible) ** 2).sum()
    loss.find_who_to_blame()
    for nombre in echelle.learnable():
        nombre.data -= 0.05 * nombre.blame
    echelle.forget_blame()

echelle.facteur   # numbers(3., blame_me=True)
```
:::

## Récap

- Un **neurone** multiplie ses entrées par des poids, ajoute un biais, et plie le résultat avec une activation.
- Une **couche** fait tourner plein de neurones à la fois : `x @ poids + biais`, avec `sb.neurons(nombre)`.
- Sans **activations**, des couches empilées se réduisent à une seule. `ignore_negatives` est le choix par défaut.
- Les poids partent **au hasard**, réduits selon le nombre d'entrées. `sb.same_luck()` rend ça reproductible.
- Crée ta propre couche avec `sb.Layer` et `think()`. `learnable()` trouve ses nombres.
- Un seul neurone ne peut pas apprendre le XOR. Deux couches le peuvent.

**Ensuite :** le [chapitre 3](./03-se-tromper-moins) transforme la boucle d'apprentissage répétitive en `be_wrong_less()` (« se tromper moins »), et explique de meilleures façons de mesurer « faux » et de faire des pas.
