# 1. Ton cerveau n'est que des nombres

**Noms sérieux :** tenseurs, différentiation automatique (autograd), rétropropagation (backpropagation).

Vu de l'extérieur, un réseau de neurones ressemble à de la magie. Vu de l'intérieur, c'est un tas de nombres, plus une astuce pour les améliorer. Ce chapitre couvre les deux.

**Tu vas apprendre :**

- ce qu'est un tenseur (smolbrain l'appelle `Numbers`, « des nombres ») ;
- comment créer et combiner des blocs de nombres ;
- la grande idée du deep learning : **trouver qui blâmer** pour une erreur ;
- comment faire apprendre un nombre, à la main, en 6 lignes.

## Des blocs de nombres

Tout ce qu'un cerveau voit, pense et répond est stocké sous forme de nombres :

- une photo est une grille de luminosités de pixels ;
- une phrase devient une liste de nombres, un par mot ;
- ce qu'un cerveau a appris, ses *poids*, est aussi un gros bloc de nombres.

Ces blocs peuvent avoir autant de dimensions qu'on veut. La **forme** (*shape*) donne la taille de chaque dimension :

| Forme | À quoi ça ressemble | Exemple |
|---|---|---|
| `()` | un seul nombre | une température |
| `(3,)` | une ligne de 3 nombres | un point en 3D |
| `(2, 3)` | une grille : 2 lignes, 3 colonnes | une minuscule image en noir et blanc |
| `(10, 28, 28)` | 10 grilles de 28 × 28 | 10 petites images |

Dans les autres librairies, ces blocs s'appellent des **tenseurs**. Dans smolbrain, ils s'appellent `Numbers`, parce que c'est ce qu'ils sont.

## Créer des nombres

```python
import smolbrain as sb

x = sb.numbers([[1, 2, 3],
                [4, 5, 6]])

x.shape   # (2, 3)
x.size    # 6
```

Quelques raccourcis pour les blocs courants :

```python
sb.zeros(2, 3)    # une grille 2 × 3 de 0
sb.ones(4)        # une ligne de quatre 1
sb.random(2, 2)   # des nombres au hasard, surtout entre -2 et 2
```

`sb.random` compte plus qu'il n'y paraît. Tout cerveau commence avec des poids au hasard, avant d'avoir appris quoi que ce soit.

::: info Pourquoi 1. et pas 1 ?
smolbrain stocke les nombres en décimaux 32 bits (`float32`). C'est assez précis pour le deep learning, et ça prend deux fois moins de mémoire que les nombres 64 bits habituels de Python. C'est pour ça que `sb.numbers([1, 2])` s'affiche `numbers([1., 2.])`.
:::

## Combiner des nombres

Les opérateurs habituels marchent, nombre par nombre :

```python
a = sb.numbers([1, 2, 3])
b = sb.numbers([10, 20, 30])

a + b     # numbers([11., 22., 33.])
a * b     # numbers([10., 40., 90.])
a * 2     # numbers([2., 4., 6.])
a ** 2    # numbers([1., 4., 9.])
```

### Quand les formes ne collent pas : le broadcasting

Qu'est-ce que ça veut dire, additionner une grille et une ligne ?

```python
grille = sb.numbers([[1, 2, 3],
                     [4, 5, 6]])     # forme (2, 3)
ligne = sb.numbers([10, 20, 30])     # forme (3,)

grille + ligne
# numbers([[11., 22., 33.],
#          [14., 25., 36.]])
```

La ligne est réutilisée pour chaque rangée. C'est le **broadcasting** (« diffusion »). La règle : on compare les formes en partant de la droite ; chaque paire de tailles doit être égale, ou l'une des deux doit valoir 1 (ou manquer).

| Formes | Ça marche ? | Pourquoi |
|---|---|---|
| `(2, 3)` et `(3,)` | oui | 3 = 3, la ligne est réutilisée pour chaque rangée |
| `(2, 3)` et `(2, 1)` | oui | la colonne est réutilisée pour chaque colonne |
| `(2, 3)` et `(4,)` | non | 3 ≠ 4 |

Quand ça ne marche pas, smolbrain le dit :

```
WrongShapeError: can't add shapes (2, 3) and (4,): they don't line up.
  try: shapes match when, from the right, each size is equal or 1. reshape one of them so they do
```

### La multiplication de matrices : `@`

`*` multiplie nombre par nombre. `@` est différent : chaque ligne du bloc de gauche rencontre chaque colonne du bloc de droite, on multiplie et on additionne.

```python
a = sb.numbers([[1, 2],
                [3, 4]])
b = sb.numbers([[5],
                [6]])

a @ b
# numbers([[17.],      1×5 + 2×6
#          [39.]])     3×5 + 4×6
```

Cette seule opération représente l'essentiel de ce que calcule un réseau de neurones. Tu la reverras dans tous les chapitres.

### Changer la forme et additionner

```python
x = sb.numbers([[1, 2, 3],
                [4, 5, 6]])

x.reshape(3, 2)   # les 6 mêmes nombres, en 3 lignes de 2
x.flatten()       # tout sur une ligne : [1, 2, 3, 4, 5, 6]
x.T               # les lignes deviennent des colonnes
x.sum()           # 21
x.sum(axis=0)     # en descendant chaque colonne : [5, 7, 9]
x.mean()          # la moyenne : 3.5
```

## La grande idée : à qui la faute ?

Voici le problème que tout cerveau doit résoudre.

Imagine un cerveau avec un seul poids `w`. Il reçoit une entrée `x`, et sa réponse est `w * x`. On veut que la réponse pour `x = 2` soit `3`. Pour l'instant `w = 0.5`, donc la réponse est `1`. Faux de 2.

**Comment changer `w` ?** Vers le haut ou vers le bas ? De combien ?

Pour mesurer « à quel point c'est faux », on utilise la **loss** (la « perte ») : l'erreur, au carré (pour qu'elle soit toujours positive, et que les grosses erreurs comptent plus) :

```
loss = (w * x - 3) ** 2 = (0.5 * 2 - 3) ** 2 = 4
```

Maintenant, la question clé : **si on bougeait `w` un tout petit peu, comment la loss changerait-elle ?** Ce nombre, c'est la part de blâme de `w`. Les mathématiciens l'appellent le *gradient*, ou la *dérivée*.

- Si le blâme est **négatif**, augmenter `w` fait baisser la loss : on pousse `w` vers le haut.
- S'il est **positif**, on pousse `w` vers le bas.
- S'il est **grand**, `w` est très responsable : on pousse plus fort.

smolbrain le calcule pour toi :

```python
w = sb.numbers([0.5], blame_me=True)   # « dis-moi ma part de blâme »
x = sb.numbers([2.0])

loss = (w * x - 3) ** 2
loss.find_who_to_blame()               # « trouve qui blâmer »

w.blame   # [-8.]
```

`-8` : négatif, donc `w` doit monter. Et pas qu'un peu.

::: details Vérifier -8 à la main (maths, facultatif)
La loss vaut `(2w - 3)²`. Sa dérivée par rapport à `w` est `2 × (2w - 3) × 2 = 4 × (2w - 3)`.
Pour `w = 0.5` : `4 × (1 - 3) = -8`. ✓
:::

## Apprendre, à la main

On peut maintenant faire apprendre `w`. La recette :

1. calculer la loss ;
2. trouver qui blâmer ;
3. déplacer `w` d'un petit pas **à l'opposé** de son blâme ;
4. oublier le blâme, et recommencer.

```python
w = sb.numbers([0.5], blame_me=True)
x = sb.numbers([2.0])
cible = sb.numbers([3.0])

for etape in range(20):
    loss = (w * x - cible) ** 2
    loss.find_who_to_blame()
    w.data -= 0.1 * w.blame      # un petit pas à l'opposé du blâme
    w.forget_blame()             # « oublier le blâme »

print(w)   # numbers([1.5], blame_me=True)
```

`w` a trouvé `1.5` tout seul, et `1.5 × 2 = 3`. Voici les premières étapes :

| Étape | `w` | réponse `w × 2` | blâme | nouveau `w` |
|---|---|---|---|---|
| 1 | 0.5 | 1.0 | -8.0 | 1.3 |
| 2 | 1.3 | 2.6 | -1.6 | 1.46 |
| 3 | 1.46 | 2.92 | -0.32 | 1.492 |
| 4 | 1.492 | 2.984 | -0.064 | 1.4984 |

Plus on s'approche, plus le blâme est petit, plus les pas sont petits.

**C'est comme ça que tous les réseaux de neurones apprennent.** Un vrai cerveau a des millions de poids au lieu d'un seul, et des façons plus malignes de faire ses pas. Mais la boucle est exactement celle-ci. Au chapitre 3, `bro.be_wrong_less()` (« se tromper moins ») la lancera pour toi.

Le `0.1` est le **learning rate** (le « taux d'apprentissage ») : la taille de chaque pas. Trop petit, et l'apprentissage prend une éternité. Trop grand, et `w` saute par-dessus la réponse, de plus en plus loin. L'exercice 2 plus bas le montre.

## Comment le blâme circule

`find_who_to_blame()` marche sur n'importe quel calcul, aussi long soit-il. Comment ?

Chaque fois que des `Numbers` sont combinés, le résultat se souvient **d'où il vient** et **comment renvoyer le blâme**. Pour `loss = (w * x - cible) ** 2`, smolbrain enregistre cette chaîne :

```
w ─────┐
       ├─ * ── - ── ** 2 ── loss
x ─────┘     │
cible ───────┘
```

`find_who_to_blame()` la parcourt à l'envers, de `loss` jusqu'à `w`. Chaque étape applique une petite règle :

| Opération | Comment le blâme repart |
|---|---|
| `a + b` | les deux reçoivent tout le blâme |
| `a * b` | le blâme de `a` est multiplié par `b`, et celui de `b` par `a` |
| `a ** p` | multiplié par `p × a ** (p - 1)` |
| `a @ b` | la même multiplication, retournée |
| `a.sum()` | chaque nombre reçoit tout le blâme |

C'est tout le secret. Chaque règle est minuscule. Enchaînées, elles trouvent le blâme de millions de poids en un seul parcours. Ça s'appelle la **rétropropagation** (*backpropagation*), et l'**autograd** est la machinerie qui la fait automatiquement.

## Juste des réponses, sans blâme

Enregistrer la chaîne coûte de la mémoire. Quand tu veux seulement des réponses, coupe l'enregistrement :

```python
with sb.no_blame():   # « sans blâme »
    reponse = w * x   # rien n'est enregistré
```

## Quand ça se passe mal

```python
(sb.numbers([1.0]) * 2).find_who_to_blame()
```

```
NothingToBlameError: nothing here can be blamed: none of the numbers that made this one were created with blame_me=True.
  try: sb.numbers(..., blame_me=True) for the numbers you want to improve
```

Traduction : rien ici ne peut être blâmé, car aucun des nombres de départ n'a été créé avec `blame_me=True`. Ajoute-le aux nombres que tu veux améliorer.

```python
w = sb.numbers([1.0, 2.0], blame_me=True)
(w * 2).find_who_to_blame()
```

```
WrongShapeError: find_who_to_blame() starts from one single number (usually the loss). this block has shape (2,).
  try: .sum() or .mean() first, to turn it into one number
```

Traduction : `find_who_to_blame()` part d'un seul nombre (en général la loss). Utilise `.sum()` ou `.mean()` avant, pour n'avoir plus qu'un nombre.

## Sous le capot

Tout ce chapitre se trouve dans [`src/smolbrain/core/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/core). Le code est écrit pour être lu (les commentaires sont en anglais) :

- [`tensor.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/core/tensor.py) : `Numbers`. Chaque opération montre son calcul et sa règle de blâme côte à côte. Commence par `__mul__`.
- [`autograd.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/core/autograd.py) : `no_blame()`, et `walk_backwards()`, qui trouve dans quel ordre le blâme doit circuler.
- [`creation.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/core/creation.py) : `numbers`, `zeros`, `ones`, `random`.

Voici la multiplication complète, calcul et règle de blâme :

```python
def __mul__(self, other):
    other = _as_numbers(other, like=self)
    out = Numbers._from_op(self.data * other.data, (self, other), "*")

    def backward():
        # a * b : le blâme de a est multiplié par b, et celui de b par a.
        self._receive_blame(_unbroadcast(out.blame * other.data, self.shape))
        other._receive_blame(_unbroadcast(out.blame * self.data, other.shape))

    out._backward = backward
    return out
```

(Un peu simplifiée : la vraie explique aussi les erreurs de forme.)

Comment être sûr que les règles sont justes ? Les tests bougent chaque entrée d'une quantité minuscule, regardent comment le résultat change, et vérifient que ça correspond au blâme calculé par smolbrain. Voir [`tests/unit/core/test_autograd.py`](https://github.com/JonGaius/smolbrain/blob/main/tests/unit/core/test_autograd.py).

## À toi

**1.** Crée une grille 3 × 4 de 1, et une ligne de 4 nombres `[1, 2, 3, 4]`. Additionne-les. Quelle est la forme du résultat ?

::: details Réponse
```python
(sb.ones(3, 4) + sb.numbers([1, 2, 3, 4])).shape   # (3, 4)
```
La ligne est réutilisée pour chacune des 3 rangées.
:::

**2.** Dans la boucle d'apprentissage, change le learning rate de `0.1` à `0.2`, puis à `0.3`. Que devient `w` ?

::: details Réponse
Avec `0.2`, `w` dépasse, puis revient : il fait des zigzags (0.5, 2.1, 1.14, 1.72, 1.37...) et finit quand même à 1.5. Avec `0.3`, chaque pas dépasse plus que le précédent (0.5, 2.9, -0.46, 4.24...), et `w` s'enfuit. Un learning rate trop grand fait exploser l'apprentissage. Le chapitre 3 montre comment le choisir.
:::

**3.** Fais apprendre deux poids à la fois : trouve `w` et `b` pour que `w * x + b` donne `5` quand `x = 2`. Pars de `w = 0` et `b = 0`.

::: details Réponse
```python
w = sb.numbers([0.0], blame_me=True)
b = sb.numbers([0.0], blame_me=True)
x = sb.numbers([2.0])

for etape in range(50):
    loss = (w * x + b - 5) ** 2
    loss.find_who_to_blame()
    w.data -= 0.05 * w.blame
    b.data -= 0.05 * b.blame
    w.forget_blame()
    b.forget_blame()

print((w * x + b).item())   # proche de 5
```
Il y a plein de bonnes réponses (`w = 2, b = 1`, `w = 2.5, b = 0`...). Avec un seul exemple, le cerveau ne peut pas les départager. Plus d'exemples règlent ça : c'est à ça que servent les données.
:::

## Récap

- Un cerveau, ce sont des blocs de nombres : `sb.numbers`, `sb.zeros`, `sb.ones`, `sb.random`.
- Les blocs se combinent avec `+ - * / ** @`, et le broadcasting étire les petits blocs pour qu'ils collent.
- La **loss** mesure à quel point une réponse est fausse.
- `find_who_to_blame()` calcule la part de blâme de chaque nombre : son **gradient**.
- Apprendre = déplacer chaque poids à l'opposé de son blâme, encore et encore.

**Ensuite :** au [chapitre 2](./02-neurones), on empile ces opérations pour former des **neurones** et des **couches** : les briques d'un vrai cerveau.
