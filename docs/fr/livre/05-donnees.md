# 5. Ce dont le cerveau apprend

**Noms sérieux :** jeux de données (datasets), chargeurs (data loaders), séparation entraînement/test, normalisation.

Jusqu'ici, chaque exemple était tapé à la main : 4 lignes pour le XOR, quelques dizaines de points pour les zones. Les vrais cerveaux apprennent avec des milliers d'exemples, parfois des millions, et ils viennent de fichiers : des tableaux, des images, du texte.

Ce chapitre parle des données : où les trouver, comment les regarder, et comment les donner à un cerveau sans se tromper soi-même.

**Tu vas apprendre :**

- ce qu'est un **dataset** (un jeu de données), et comment regarder dedans ;
- les datasets fournis avec smolbrain, de 150 fleurs à 60 000 chiffres écrits à la main ;
- comment charger tes propres données, depuis des listes ou un fichier CSV ;
- pourquoi il faut toujours **garder des exemples pour plus tard** ;
- quoi faire quand des nombres manquent, ou qu'ils ont des tailles très différentes.

## Un dataset

Un dataset garde ensemble les exemples et leurs bonnes réponses, avec ce qu'ils veulent dire. smolbrain en fournit quelques-uns. Le plus petit est le dataset le plus célèbre du monde : 150 iris, mesurés à la main en 1936.

```python
import smolbrain as sb

fleurs = sb.datasets.flowers()
fleurs   # Dataset("flowers": 150 examples of 4 columns, answers one of: setosa, versicolor, virginica)
```

Avant de donner des données à un cerveau, **regarde-les toujours**. La plupart des erreurs en machine learning sont dans les données : la mauvaise colonne prise comme réponse, des prix en centimes au lieu d'euros, des images à l'envers. `sb.peek` (« jeter un œil ») montre les premiers exemples :

```python
sb.peek(fleurs, 5)
```

```
flowers: 150 examples of 4 columns, answers one of: setosa, versicolor, virginica

  sepal_length  sepal_width  petal_length  petal_width  ->  kind
           5.1          3.5           1.4          0.2  ->  setosa
           4.9            3           1.4          0.2  ->  setosa
           4.7          3.2           1.3          0.2  ->  setosa
           4.6          3.1           1.5          0.2  ->  setosa
             5          3.6           1.4          0.2  ->  setosa
```

Chaque fleur, c'est 4 mesures en centimètres (la longueur et la largeur de deux sortes de pétales), et son espèce (*kind*) : une parmi 3.

## En garder pour plus tard

Voici le piège. Un cerveau avec assez de nombres peut apprendre ses exemples **par cœur**. Interroge-le sur ces mêmes exemples, il est parfait. Interroge-le sur une nouvelle fleur, il peut être perdu. Tester un cerveau sur les exemples avec lesquels il a appris, c'est noter un élève avec exactement les questions qu'il a révisées.

Alors avant d'apprendre, on met des exemples de côté, et on ne les montre pas au cerveau :

```python
sb.same_luck(0)
apprentissage, plus_tard = sb.split(fleurs, keep_for_later=0.2)
```

```
apprentissage   # Dataset("flowers": 120 examples of 4 columns, ...)
plus_tard       # Dataset("flowers": 30 examples of 4 columns, ...)
```

`split` (« séparer ») mélange d'abord les fleurs (elles sont rangées par espèce dans le fichier : sans mélange, les 30 dernières seraient toutes des virginica), puis en garde 20 % pour plus tard (*keep for later*).

Maintenant, on donne ses données au cerveau avec `here_is_stuff` (« voilà des trucs »), et on l'entraîne. `be_wrong_less` n'a besoin de rien d'autre :

```python
bro = sb.Brain("flowers")
bro.thinks_with(16)
bro.here_is_stuff(apprentissage)
bro.be_wrong_less(times=100)
```

```
brain "flowers" looks at 4 columns and answers one of: setosa, versicolor, virginica (from the flowers data)
round   1/100  wrong by 2.2701
round  10/100  wrong by 0.9061
...
round 100/100  wrong by 0.1858
```

Le dataset a dit au cerveau ce qu'il répond : pas besoin de deviner. Maintenant, le vrai test, sur les 30 fleurs qu'il n'a jamais vues :

```python
devinettes = bro.guess(plus_tard)
justes = sum(d == r for d, r in zip(devinettes, plus_tard.right_answers()))
print(f"{justes} justes sur {len(plus_tard)}")   # 30 justes sur 30
```

`right_answers()` donne les bonnes réponses avec les mêmes mots que `guess` : ici, les noms des espèces. 30 sur 30, sur des fleurs qu'il n'avait jamais vues : il a vraiment appris. (Le chapitre 6 fera ce comptage pour toi, et bien plus.)

```python
bro.guess([5.1, 3.5, 1.4, 0.2])   # 'setosa'
bro.guess([6.5, 3.0, 5.5, 2.0])   # 'virginica'
```

## Tes propres données

### Depuis des listes

Si tes données sont déjà dans Python, `sb.from_lists` en fait un dataset. Les noms deviennent des choix, par ordre alphabétique :

```python
donnees = sb.from_lists([[0, 0], [0, 1], [1, 0], [1, 1]], ["pareil", "différent", "différent", "pareil"])
donnees   # Dataset("data": 4 examples of 2 columns, answers one of: différent, pareil)
```

### Depuis un fichier CSV

Un fichier CSV, c'est un tableau enregistré en texte : une première ligne avec les noms des colonnes, puis un exemple par ligne. Tous les tableurs savent en enregistrer. Voici `meteo.csv` : est-ce que je suis sorti, selon le temps qu'il faisait ?

```
heures_de_soleil,pluie_mm,temperature,sorti
9,0,24,oui
1,14,9,non
6,2,18,oui
0,25,7,non
8,1,21,oui
2,8,12,non
7,0,15,oui
3,10,20,non
5,3,16,oui
1,0,4,non
```

`sb.from_csv` a besoin du fichier, et du nom de la colonne que le cerveau doit apprendre à donner (*answer*) :

```python
meteo = sb.from_csv("meteo.csv", answer="sorti")
meteo   # Dataset("meteo": 10 examples of 3 columns, answers one of: non, oui)
```

```python
sb.same_luck(0)
bro = sb.Brain("dehors")
bro.thinks_with(sb.make_it_fair(), 8)
bro.be_wrong_less(meteo, times=100, quiet=True)

bro.guess([7, 0, 22])    # 'oui' : soleil, sec, il fait bon
bro.guess([0, 20, 10])   # 'non' : pluie et froid
```

(`sb.make_it_fair()` est expliqué juste en dessous.) Les colonnes dont tu ne veux pas peuvent être laissées de côté avec `ignore=["colonne", ...]`. Une colonne de mots ne peut pas entrer telle quelle dans un cerveau : `from_csv` te dit laquelle, et propose de la laisser de côté.

## Des nombres équitables

Essayons plus dur : le prix des maisons. `sb.datasets.houses()`, ce sont 20 640 quartiers de Californie, en 1990. Il est téléchargé la première fois (1,4 Mo), puis gardé sur ton ordinateur.

```python
maisons = sb.datasets.houses()
sb.peek(maisons, 3)
```

```
houses: 20,640 examples of 8 columns, answers a number

  longitude  latitude  housing_median_age  total_rooms  total_bedrooms  population  households  median_income  ->  price
    -122.23     37.88                  41          880             129         322         126         8.3252  ->  4.526
    -122.22     37.86                  21         7099            1106        2401        1138         8.3014  ->  3.585
    -122.24     37.85                  52         1467             190         496         177         7.2574  ->  3.521
```

Les colonnes : la position, l'âge des maisons, le nombre de pièces (*rooms*) et de chambres (*bedrooms*), d'habitants, de foyers, et le revenu (*income*). Le prix est en centaines de milliers de dollars : `4.526` veut dire 452 600 $. Entraînons :

```python
sb.same_luck(0)
apprentissage, plus_tard = sb.split(maisons, keep_for_later=0.2)

bro = sb.Brain("prices")
bro.thinks_with(64, 64)
bro.be_wrong_less(apprentissage, times=20)
```

```
BadDataError: example 5 (counting from 0) has a missing value in "total_bedrooms".
  try: start with sb.make_it_fair(fill_missing=True): bro.thinks_with(sb.make_it_fair(fill_missing=True), ...)
```

Certains quartiers n'ont pas de nombre de chambres : la case était vide dans le fichier. Un cerveau ne peut pas calculer avec « rien » : un seul nombre manquant transformerait tous les résultats en n'importe quoi. Alors smolbrain s'arrête, dit où, et propose une solution.

Mais il y a un deuxième problème, plus discret, dans ce tableau. Regarde les tailles : `total_rooms` est dans les milliers, `median_income` autour de 8. Le blâme de chaque poids grandit avec la taille de son entrée : les grosses colonnes reçoivent des milliers de fois plus de blâme, et le cerveau met tous ses efforts sur elles, même quand les petites comptent plus. Ici, le revenu est le meilleur indice du prix !

`sb.make_it_fair()` (« rends ça équitable ») règle les deux problèmes. C'est une couche qui se met **en premier** :

- avant l'apprentissage, elle regarde une fois toutes les données d'apprentissage, et note la moyenne et l'écart habituel de chaque colonne ;
- ensuite, elle ramène chaque colonne autour de 0, avec un écart de 1. Un quartier avec « beaucoup plus de pièces que d'habitude » et un avec « beaucoup plus de revenus que d'habitude » ont maintenant des nombres de la même taille ;
- avec `fill_missing=True` (« remplir les manques »), une valeur manquante est remplacée par la moyenne de sa colonne.

```python
bro = sb.Brain("prices")
bro.thinks_with(sb.make_it_fair(fill_missing=True), 64, 64)
bro.be_wrong_less(apprentissage, times=20)
```

```
brain "prices" looks at 8 columns and answers a number (from the houses data)
round  1/20  wrong by 0.5158
round  2/20  wrong by 0.3704
...
round 20/20  wrong by 0.2904
```

À quel point se trompe-t-il sur les quartiers gardés pour plus tard ?

```python
bro.how_wrong(plus_tard)   # 0.2928
```

À peu près autant que sur ceux avec lesquels il a appris : il ne les a pas appris par cœur. Et comme `make_it_fair` est une couche, **le cerveau se souvient de l'échelle**. Tu peux lui donner des nombres bruts, comme le premier quartier du tableau :

```python
bro.guess([-122.23, 37.88, 41, 880, 129, 322, 126, 8.3252])   # 3.63, donc 363 000 $
```

Le vrai prix était de 452 600 $ : pas parfait, mais dans le bon coin. (L'échelle a été apprise sur les données d'apprentissage seulement. C'est important : si `make_it_fair` avait aussi vu les exemples gardés pour plus tard, un peu du test aurait fuité dans l'apprentissage.)

## 60 000 chiffres

Place à du lourd. `sb.datasets.digits()`, ce sont 60 000 chiffres écrits à la main, scannés en 28 x 28 pixels. Il est téléchargé la première fois (10 Mo). Son nom dans le reste du monde, c'est **MNIST** : presque tous les cours de deep learning commencent ici.

```python
chiffres = sb.datasets.digits()
chiffres   # Dataset("digits": 60,000 examples of 28 x 28 images, answers one of 10 choices)
```

`peek` dessine les images avec des caractères, du plus sombre au plus clair : ` .:-=+*#%@`.

```python
sb.peek(chiffres, 4)
```

```
             ...=+*.*@@=                     :%@@@%                               :%.                          =@@:
       :%@@@@@@@@@%*@@#:                   :%@@@%%@@=             =*              +#.                         =@@@:
       .%@@@@@#*@@                       :%@@@@@@-#@*             %*             *@*                        :%@@#.
           +@#                         .*@@@* -=.  @@*           =@*            .%@:                       .@@@#
            #@%*=                     :@@%-..      @@#           *@=          -*@@%.                      =@@@=
             -%@@@+.                 -@@#          @@#           *@%###@@@%#@@%*@@.                     .@@@#.
               .-@@@:                -@%.        +@@#             =*****-:     *@%                     :%@@@.
            .+%@@@@#                 -@%      =%@@*                            *@:                     @@@#
        .:%@@@@@@#-                  -@@@%%@@@@%*:                             *@-                   :%@@@.
    :*%@@@@@@#-                      .#@@@@@%+                                 *@+                   :@@%
    +@@@#++.                                                                   -@+                   .#@%

            -> 5                           -> 0                           -> 4                           -> 1
```

Chaque image, c'est 28 x 28 nombres, de 0 (noir) à 1 (blanc). Le cerveau veut une ligne de nombres par exemple : `sb.flatten()` d'abord (chapitre 2).

```python
sb.same_luck(0)
apprentissage, plus_tard = sb.split(chiffres, keep_for_later=0.2)

bro = sb.Brain("digits")
bro.thinks_with(sb.flatten(), 128)
bro.here_is_stuff(apprentissage)
bro.be_wrong_less(times=3)
```

```
brain "digits" looks at 28 x 28 images and answers one of 10 choices (from the digits data)
round 1/3  wrong by 0.2505
round 2/3  wrong by 0.1639
round 3/3  wrong by 0.1463
```

Celui-là prend un peu de temps : une vingtaine de secondes sur un portable. Avec 48 000 exemples, le cerveau apprend tout seul par bouchées de 32 (chapitre 3) : ça fait 1 500 pas par tour. (Au-delà de 1 000 exemples, il le fait toujours. Tu peux choisir une autre taille avec `bite_size=`.)

```python
justes = sum(d == r for d, r in zip(bro.guess(plus_tard), plus_tard.right_answers()))
print(f"{justes} justes sur {len(plus_tard)}")   # 11448 justes sur 12000
```

**95,4 %** de chiffres qu'il n'avait jamais vus, après 3 tours, avec une seule couche de 128 neurones. C'est le cerveau du chapitre 2, nourri avec beaucoup de données.

::: tip Le test officiel
Les créateurs de MNIST ont gardé à part 10 000 autres chiffres, pour que tout le monde teste ses cerveaux sur les mêmes : `sb.datasets.digits(test_set=True)`. Pour comparer ton cerveau à d'autres, utilise ceux-là.
:::

## Les datasets

| Dataset | Ce que c'est | Exemples | Réponses | Taille |
|---|---|---|---|---|
| `sb.datasets.flowers()` | 4 mesures d'iris | 150 | une espèce parmi 3 | fourni avec smolbrain |
| `sb.datasets.houses()` | des quartiers de Californie, en 1990 | 20 640 | un prix | 1,4 Mo |
| `sb.datasets.digits()` | des chiffres écrits à la main, 28 x 28 | 60 000 | un chiffre parmi 10 | 10 Mo |
| `sb.datasets.clothes()` | des photos de vêtements, 28 x 28 | 60 000 | t-shirt, pantalon, basket... | 26 Mo |

Les téléchargements n'ont lieu qu'une fois, et sont gardés dans `~/.cache/smolbrain`. smolbrain vérifie l'empreinte de chaque fichier : si un téléchargement est abîmé, il est jeté au lieu d'apprendre n'importe quoi à ton cerveau sans rien dire.

Crédits : flowers par R. A. Fisher (1936, UCI Machine Learning Repository) ; houses par R. K. Pace et R. Barry (1997, StatLib), dans la version du livre *Hands-On Machine Learning* d'A. Géron ; digits vient de MNIST, par Y. LeCun, C. Cortes et C. Burges ; clothes vient de Fashion-MNIST, par Zalando Research.

Les images de tes propres dossiers viendront au chapitre 8, avec les cerveaux qui voient ; le texte au chapitre 11, avec les cerveaux qui parlent.

::: tip Tu viens de PyTorch, Keras ou pandas ?
`sb.split` est `train_test_split`, `sb.peek` est `head()` (aussi `sb.head`), `sb.from_csv` est `read_csv` (aussi `sb.read_csv`), `sb.make_it_fair()` est une couche `Normalization` (aussi `sb.Normalization`), avec `get_to_know` pour `adapt`. `bro.here_is_stuff(donnees)` puis `bro.be_wrong_less()`, c'est `model.fit(x, y)`.
:::

## Sous le capot

Le code est dans [`src/smolbrain/data/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/data) :

- [`dataset.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/dataset.py) : `Dataset`, `from_lists`, `split` et `shuffle`. Un dataset, c'est deux `Numbers` (les entrées et les réponses) et quelques mots à leur sujet. `split` tient en trois lignes : mélanger les positions, couper, `pick` les deux parts.
- [`loaders.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/loaders.py) : `from_csv`, avec le module `csv` de Python. Une case vide devient `NaN`, « not a number » (pas un nombre) : la façon dont l'ordinateur écrit « manquant ».
- [`peek.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/peek.py) : les tableaux et les dessins. Deux lignes de pixels font une ligne de caractères, parce qu'un caractère est environ deux fois plus haut que large.
- [`datasets/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/data/datasets) : d'où vient chaque dataset, comment il est téléchargé et vérifié, et comment les fichiers MNIST sont lus. Chaque fichier d'images commence par quelques nombres qui donnent sa forme, puis un octet par pixel.
- [`layers/scaling.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/scaling.py) : `make_it_fair`. Son cœur tient en une ligne, `(x - moyenne) / ecart`. Avant l'entraînement, `be_wrong_less` appelle `get_to_know(inputs)` (« faire connaissance ») sur chaque couche qui a besoin de voir les données d'abord.

## À toi

**1.** Entraîne le cerveau des fleurs sur **les 150** fleurs, et compte combien il en trouve sur les 150. Puis fais-le de la façon honnête, comme dans ce chapitre. Pourquoi le premier nombre n'est-il pas fiable ?

::: details Réponse
Avec `sb.same_luck(0)` et 100 tours, il en trouve 146 sur les 150 fleurs avec lesquelles il a appris.

Sur les exemples avec lesquels il a appris, un cerveau est noté sur des questions qu'il a déjà vues. Un cerveau qui les aurait apprises par cœur aurait une note parfaite et serait inutile sur de nouvelles fleurs. Seuls les exemples gardés pour plus tard disent comment il s'en sortira dans la vraie vie. (Ici, le cerveau a bien appris : il trouve aussi 30 sur 30 sur les fleurs gardées pour plus tard. Mais on ne peut le savoir qu'en les testant.)
:::

**2.** Charge `sb.datasets.clothes()`, jette un œil à quelques photos, puis entraîne le même cerveau que pour les chiffres (3 tours). Combien en trouve-t-il sur `sb.datasets.clothes(test_set=True)` ?

::: details Réponse
```python
vetements = sb.datasets.clothes()
sb.peek(vetements, 4)

sb.same_luck(0)
bro = sb.Brain("clothes")
bro.thinks_with(sb.flatten(), 128)
bro.be_wrong_less(vetements, times=3)

test = sb.datasets.clothes(test_set=True)
justes = sum(d == r for d, r in zip(bro.guess(test), test.right_answers()))
print(f"{justes} justes sur {len(test)}")   # 8478 justes sur 10000
```

Environ 85 % : plus dur que les chiffres. Une chemise et un t-shirt, en 28 x 28 pixels, se ressemblent beaucoup. Et les réponses sont des noms : `bro.guess(...)` dit `'sneaker'` (basket), pas `7`.
:::

**3.** Dans le cerveau des maisons, devine à nouveau le premier quartier, mais avec son nombre de chambres manquant : `float("nan")` au lieu de `129`. Pourquoi la devinette change-t-elle ?

::: details Réponse
```python
bro.guess([-122.23, 37.88, 41, 880, float("nan"), 322, 126, 8.3252])   # 2.91
```

`make_it_fair(fill_missing=True)` remplace la valeur manquante par le nombre moyen de chambres des quartiers d'apprentissage : environ 540. Mais ce quartier n'a que 880 pièces en tout ! 540 chambres sur 880 pièces, c'est un drôle de quartier, et la devinette du cerveau baisse. Remplir vaut mieux que rien, mais c'est une supposition, pas la vérité.
:::

## Récap

- Un **dataset** garde ensemble les exemples et les réponses. `sb.peek(donnees)` les montre : regarde toujours avant d'apprendre.
- `sb.datasets.flowers()`, `houses()`, `digits()`, `clothes()` sont prêts à l'emploi. Tes propres données : `sb.from_lists(entrees, reponses)` ou `sb.from_csv(fichier, answer="colonne")`.
- `apprentissage, plus_tard = sb.split(donnees, keep_for_later=0.2)` : ne teste jamais un cerveau sur ce avec quoi il a appris.
- `bro.here_is_stuff(apprentissage)`, puis `bro.be_wrong_less(times=...)`. Au-delà de 1 000 exemples, le cerveau apprend par bouchées de 32.
- `sb.make_it_fair()` en première couche met toutes les colonnes à la même échelle, et s'en souvient. `fill_missing=True` remplit les valeurs manquantes.

**Ensuite :** au chapitre 6, le cerveau fait ses preuves. `bro.prove_it(plus_tard)` compte ce qu'il trouve, `bro.where_it_fails(plus_tard)` montre ce qu'il confond, et `bro.show_progress()` dessine comment s'est passé son apprentissage.
