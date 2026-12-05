# 9. Faire plus avec moins

**Noms sérieux :** quantification (8 et 4 bits), précision mixte, budget mémoire.

smolbrain est fait pour des ordinateurs comme le tien : pas de grosse carte graphique, quelques gigaoctets de mémoire, d'autres programmes ouverts en même temps. Jusqu'ici, on ne s'est jamais demandé combien coûte un cerveau. Les cerveaux des chiffres du chapitre 8 ont appris sans problème. Un cerveau plus gros, ou des images plus grandes, et l'ordinateur commence à peiner, puis abandonne.

Ce chapitre parle de la facture : combien de mémoire il faut à un cerveau, **avant** qu'il commence à apprendre, et comment le rendre plus petit.

**Tu vas apprendre :**

- à demander ce que ton ordinateur a ;
- à savoir combien de mémoire l'apprentissage va prendre, ligne par ligne, avant qu'il commence ;
- pourquoi les petites bouchées économisent la mémoire, et comment garder quand même les pas des grosses ;
- à **serrer** un cerveau qui a appris : 4 fois plus petit, avec les mêmes réponses ;
- pourquoi smolbrain n'apprend pas avec des nombres plus petits (pour l'instant).

On part des chiffres, comme au chapitre 8 :

```python
import smolbrain as sb

digits = sb.datasets.digits()
sb.same_luck(0)
learning, later = sb.split(digits, keep_for_later=0.2)
```

## Qu'est-ce que j'ai ?

D'abord, l'ordinateur :

```python
sb.what_can_i_afford()
```

```
this computer (macOS):
  memory:     16.0 GB, 6.8 GB free right now
  processor:  4 cores
  graphics card: not used (unless sb.run_on("gpu"))
```

Le tien dira autre chose, bien sûr. Le nombre qui compte est la mémoire **libre** (*free*) : ce qui reste une fois que le système et tes autres programmes ont pris leur part. Elle change tout le temps. Ferme ton navigateur, et elle monte.

La carte graphique n'est pas utilisée : smolbrain calcule avec le processeur, à travers NumPy. Le chapitre 14 rend le processeur plus rapide, et dit quand une carte graphique en vaut la peine.

## Combien coûte l'apprentissage ?

Maintenant, le cerveau à plat du chapitre 6. `bro.budget()` compte ce que l'apprentissage va prendre, sans rien apprendre :

```python
flat = sb.Brain("digits")
flat.thinks_with(sb.flatten(), 128)
flat.here_is_stuff(learning)
flat.budget()
```

```
brain "digits": memory needed to learn, in bites of 32

  its numbers          101,770 numbers           397.5 KB
  their blame          one per number            397.5 KB
  smart_steps' memory  2 per number              795.1 KB
  one step             working it out              1.9 MB
  one bite of 32       thinking, then blaming    199.5 KB
  the data             48,000 examples           143.7 MB
  total                                          147.4 MB

it fits: 2% of the 6.5 GB free on this computer.
```

(6.5 GB libres, plus 6.8 GB : charger les chiffres en a pris un peu.)

Chaque ligne est quelque chose qui reste en mémoire pendant que le cerveau apprend :

- **its numbers**, ses nombres : 101 770 nombres de 4 octets chacun (un `float32`, du chapitre 1). 407 080 octets, soit 397,5 Ko (un Ko fait 1 024 octets).
- **their blame**, leur blâme : `find_who_to_blame()` donne à chaque nombre son blâme, un nombre lui aussi. Encore la même taille.
- **smart_steps' memory**, la mémoire des pas : `smart_steps` (chapitre 3) retient 2 nombres de plus pour chacun : où il allait, et à quel point il sautait. `plain_steps` n'en retient qu'un.
- **one step**, un pas : calculer un pas demande quelques nombres pour un instant, une couche à la fois. La plus grosse couche compte.
- **one bite**, une bouchée : pendant que le cerveau réfléchit à une bouchée de 32 exemples, il garde chaque nombre qu'il calcule, parce que `find_who_to_blame()` en aura besoin. Puis chacun d'eux reçoit son blâme.
- **the data**, les données : les 48 000 images, qui attendent leur tour. 48 000 x 784 pixels x 4 octets.

Surprise : le cerveau est petit. Ce sont les **données** qui prennent presque toute la place. C'est souvent le cas avec les petits cerveaux : 143,7 Mo d'images, pour 400 Ko de cerveau.

## Un cerveau qui voit coûte plus cher

Le cerveau qui voit, du chapitre 8, a 4 fois moins de nombres :

```python
sb.same_luck(0)
bro = sb.Brain("digits that see")
bro.thinks_with(
    sb.pattern_finder(8),
    sb.shrink(2),
    sb.pattern_finder(16),
    sb.shrink(2),
    sb.flatten(),
    64,
)
bro.here_is_stuff(learning)
bro.budget()
```

```
brain "digits that see": memory needed to learn, in bites of 32

  its numbers          27,562 numbers            107.7 KB
  their blame          one per number            107.7 KB
  smart_steps' memory  2 per number              215.3 KB
  one step             working it out            500.0 KB
  one bite of 32       thinking, then blaming     17.3 MB
  the data             48,000 examples           143.7 MB
  total                                          161.9 MB

it fits: 2% of the 6.5 GB free on this computer.
```

Moins de nombres, mais une bouchée 87 fois plus chère : 17,3 Mo au lieu de 199,5 Ko. Pourquoi ? Regarde ce qu'il garde pour **une seule** image. Le premier chercheur de motifs donne 8 cartes de 26 x 26 : 5 408 nombres. Le cerveau à plat gardait 128 nombres dans sa première couche. Les chercheurs de motifs utilisent peu de poids, mais font de grandes cartes, et chaque carte est gardée jusqu'à ce que le blâme soit partagé.

Donc la taille d'une bouchée compte beaucoup. Demande des bouchées de 512 :

```python
bro.budget(bite_size=512)
```

```
brain "digits that see": memory needed to learn, in bites of 512

  its numbers          27,562 numbers            107.7 KB
  their blame          one per number            107.7 KB
  smart_steps' memory  2 per number              215.3 KB
  one step             working it out            500.0 KB
  one bite of 512      thinking, then blaming    276.1 MB
  the data             48,000 examples           143.7 MB
  total                                          420.8 MB

it fits: 6% of the 6.5 GB free on this computer.
```

Des bouchées 16 fois plus grosses, 16 fois plus de mémoire pour la bouchée : 276,1 Mo. Tout le reste ne bouge pas. Ici, ça rentre. Avec des images de 224 x 224, comme de vraies photos, le même cerveau aurait besoin de 64 fois plus par bouchée. C'est là que les ordinateurs abandonnent.

## C'est vrai ?

Un budget n'est utile que s'il est juste. Python peut mesurer la mémoire que prend vraiment un programme, avec `tracemalloc`, qui vient avec Python. Il compte chaque octet que NumPy demande, et retient le point le plus haut :

```python
import tracemalloc

tracemalloc.start()
bro.be_wrong_less(times=1, bite_size=512)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print(f"{peak / 1024**2:.1f} MB")
```

```
round 1/1  wrong by 0.3378
304.2 MB
```

Les données étaient déjà chargées avant `tracemalloc.start()`, donc elles ne sont pas dans les 304,2 Mo. Sans les données, le budget disait 420,8 - 143,7 = 277,1 Mo. 304,2 Mo mesurés : le budget est environ 10 % en dessous. Assez proche pour décider si ça rentre, et c'est son travail. Pour des bouchées de 32, il dit 18,2 Mo, et la mesure donne 21,7 Mo.

::: tip Le budget a trouvé deux fuites
Pendant l'écriture de ce chapitre, les premières mesures étaient **10 fois** plus hautes que le budget : environ 1 Go. Le budget avait raison ; smolbrain avait tort. Deux choses gaspillaient la mémoire :

- chaque calcul retenait comment partager son blâme avec une petite fonction, et cette fonction retenait le calcul. Une boucle : Python ne libère ces boucles que de temps en temps, donc les vieilles bouchées s'empilaient en mémoire. Maintenant, la fonction reçoit le calcul quand on l'appelle, et ne retient rien.
- vérifier que les données n'avaient pas de valeurs manquantes en faisait deux copies complètes. Maintenant, smolbrain additionne tout : une valeur manquante rend la somme manquante aussi, et seulement alors il regarde de plus près.

Les deux sont corrigées, et le budget est maintenant à 10 ou 20 % de la vérité. Une bonne raison de compter avant de mesurer.
:::

## Faire semblant d'avoir de grosses bouchées

Les petites bouchées prennent moins de mémoire. Mais elles changent aussi l'apprentissage : chaque pas suit un plus petit échantillon des données, donc il saute plus. Parfois, on veut les pas des grosses bouchées, sans la mémoire.

L'astuce : manger 16 bouchées de 32, additionner leur blâme, et faire **un seul** pas. C'est exactement le pas que donnerait une bouchée de 512, parce que le blâme d'une bouchée est la somme du blâme de ses exemples. Une seule bouchée de 32 est en mémoire à la fois.

```python
sb.same_luck(0)
small = sb.Brain("digits that see")
small.thinks_with(
    sb.pattern_finder(8),
    sb.shrink(2),
    sb.pattern_finder(16),
    sb.shrink(2),
    sb.flatten(),
    64,
)
small.here_is_stuff(learning)
small.pretend_bigger_bites(16)
small.budget()
```

```
brain "digits that see": memory needed to learn, in bites of 32, 16 per step (it feels like 512)

  its numbers          27,562 numbers            107.7 KB
  their blame          one per number            107.7 KB
  smart_steps' memory  2 per number              215.3 KB
  one step             working it out            500.0 KB
  one bite of 32       thinking, then blaming     17.3 MB
  the data             48,000 examples           143.7 MB
  total                                          161.9 MB

it fits: 2% of the 6.5 GB free on this computer.
```

Maintenant, on apprend, mesuré comme avant :

```python
tracemalloc.start()
small.be_wrong_less(times=1, bite_size=32)
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
print(f"{peak / 1024**2:.1f} MB")
bro.prove_it(later)
small.prove_it(later)
```

```
round 1/1  wrong by 0.3379
21.7 MB
right 11,625 times out of 12,000: 96.9%
(always answering 1 would be right 11.1% of the time)
right 11,622 times out of 12,000: 96.9%
(always answering 1 would be right 11.1% of the time)
```

Presque la même perte (0,3379 au lieu de 0,3378), les mêmes 96,9 %, et 14 fois moins de mémoire : 21,7 Mo au lieu de 304,2 Mo. Les petites différences viennent des arrondis : additionner 16 blâmes, puis diviser, n'arrondit pas exactement comme additionner 512 d'un coup.

Le prix, c'est le temps. Beaucoup de petites bouchées sont plus lentes qu'une grosse : NumPy est plus rapide sur de grands tableaux. Sur mon ordinateur, environ 55 secondes au lieu de 40 pour ce tour.

`bro.why()` s'en souvient : "it takes one step every 16 bites (pretend_bigger_bites): you said so."

## Serrer un cerveau

L'apprentissage est fini. Maintenant, le cerveau n'a plus qu'à répondre, peut-être sur un petit ordinateur, ou envoyé par mail. Prends un cerveau à plat qui a appris, comme au chapitre 6. `bro.weigh()` (chapitre 7) dit ce qu'il pèse :

```python
sb.same_luck(0)
flat = sb.Brain("digits")
flat.thinks_with(sb.flatten(), 128)
flat.here_is_stuff(learning)
flat.be_wrong_less(times=3, quiet=True)
flat.prove_it(later)
flat.weigh()
```

```
right 11,457 times out of 12,000: 95.5%
(always answering 1 would be right 11.1% of the time)
brain "digits": 101,770 numbers
  in memory: 397.5 KB (4 bytes per number: float32)
  on disk:   not kept yet. bro.keep("digits.smol") keeps it
```

Chaque poids est un `float32` : 32 bits, très précis, comme 0,12345678. Le cerveau n'a pas besoin d'autant de précision. Si chaque poids est un peu arrondi, ses réponses changent à peine. Donc une fois qu'il a appris, ses poids peuvent être **serrés** dans moins de bits :

- **16 bits** : le même genre de nombre (un `float16`), moins précis. La moitié de la place.
- **8 bits** : chaque poids devient un nombre entier de -127 à 127. Pour le retrouver, chaque neurone garde une **échelle** (*scale*) : poids ≈ nombre entier x échelle. L'échelle est choisie pour que le plus grand poids du neurone devienne 127. Un quart de la place.

Garde une copie d'abord, parce que serrer ne se défait pas :

```python
flat.keep("digits")
flat.squeeze(8)
flat.prove_it(later)
flat.weigh()
```

```
kept brain "digits" in digits.smol: 101,770 numbers, 399.2 KB.
brain "digits" squeezed to 8 bits: 397.5 KB -> 100.3 KB in memory.
right 11,459 times out of 12,000: 95.5%
(always answering 1 would be right 11.1% of the time)
brain "digits": 101,770 numbers
  in memory: 100.3 KB (weights squeezed to 8 bits)
  on disk:   399.2 KB (digits.smol)
```

4 fois plus petit, et toujours 95,5 % : 2 bonnes réponses de plus, même, par chance. L'arrondi a fait bouger quelques réponses qui étaient sur le fil, certaines du bon côté. ("on disk" est la copie gardée avant de serrer.)

Comment réfléchit-il, avec des nombres entiers ? Juste avant que chaque couche réfléchisse, ses poids sont dépliés en `float32` : nombre entier x échelle. Puis les poids dépliés sont jetés. La mémoire reste petite, et les calculs sont les calculs habituels.

Seuls les poids sont serrés, pas les biais : il y en a peu, et de petits changements comptent plus pour eux.

Les cerveaux serrés sont gardés serrés :

```python
flat.keep("digits-8bits")
half = sb.open("digits")
half.squeeze(16)
half.prove_it(later)
half.keep("digits-16bits")
```

```
kept brain "digits" in digits-8bits.smol: 101,770 numbers, 102.3 KB.
brain "digits" squeezed to 16 bits: 397.5 KB -> 199.0 KB in memory.
right 11,457 times out of 12,000: 95.5%
(always answering 1 would be right 11.1% of the time)
kept brain "digits" in digits-16bits.smol: 101,770 numbers, 200.9 KB.
```

| fichier | poids | taille | juste sur `later` |
|---|---|---|---|
| `digits.smol` | 32 bits | 399,2 Ko | 95,5 % |
| `digits-16bits.smol` | 16 bits | 200,9 Ko | 95,5 % |
| `digits-8bits.smol` | 8 bits | 102,3 Ko | 95,5 % |

En 16 bits, pas une seule réponse n'a changé.

Un cerveau serré peut répondre, mais pas apprendre : ses poids sont arrondis, et l'arrondi n'a pas de blâme.

```python
again = sb.open("digits-8bits")
again.be_wrong_less(times=1)
```

```
WrongThingError: brain "digits" is squeezed: it can answer, but not learn anymore. its weights are rounded, and rounding has no blame.
  try: learn first, then squeeze. keep a copy before squeezing: bro.keep(file), then bro.squeeze()
```

Et `again.why()` s'en souvient : "its weights were squeezed to 8 bits: 397.5 KB became 100.3 KB. it can answer, but not learn anymore."

## Rentrer dedans

Souvent, les bits, on s'en fiche. On a de la place pour tant, et on veut que le cerveau rentre. `bro.fit_in()` serre juste assez :

```python
small = sb.open("digits")
small.fit_in("150KB")
```

```
brain "digits" squeezed to 8 bits to fit in 150.0 KB: 397.5 KB -> 100.3 KB in memory.
```

16 bits prendrait 199,0 Ko : trop. 8 bits rentre. Avec de la place pour 500KB, il ne serrerait rien, et le dirait. Et avec trop peu :

```python
sb.open("digits").fit_in("50KB")
```

```
TooBigError: brain "digits" doesn't fit in 50.0 KB, even squeezed to 8 bits: it still takes 100.3 KB.
  try: a smaller brain: fewer neurons, or pattern finders and shrinks before them
```

## Pourquoi ne pas apprendre en 16 bits ?

Si des nombres de 16 bits suffisent pour répondre, pourquoi ne pas apprendre avec, et économiser la moitié de la mémoire dès le début ? Les grosses bibliothèques font exactement ça, sur des cartes graphiques. Son nom sérieux est la *précision mixte* (*mixed precision*).

Sur le processeur, avec NumPy, c'est une mauvaise idée. Mesure-le :

```python
import time

for kind in ("float32", "float16"):
    a = sb.numbers(sb.random(1000, 1000).tolist(), dtype=kind)
    start = time.perf_counter()
    a @ a
    print(f"{kind}: {time.perf_counter() - start:.3f} seconds")
```

Sur mon ordinateur, `float32` a pris environ 0,02 seconde, et `float16` environ 12 secondes : **500 fois plus lent**. Additionner et multiplier nombre par nombre, environ 30 fois plus lent. Tes nombres seront différents, mais pas l'ordre de grandeur.

Pourquoi ? Les processeurs calculent les `float32` directement, avec des circuits spéciaux, plein de nombres à la fois. La plupart n'ont pas de circuits pour les `float16` : NumPy transforme chaque nombre en `float32`, calcule, et le retransforme. Les cartes graphiques, elles, ont ces circuits : pour elles, 16 bits, c'est à la fois plus petit et plus rapide. Ce sera pour le chapitre 14.

Donc dans smolbrain, pour l'instant : on apprend en 32 bits, on serre après.

::: tip Tu viens de PyTorch ou de Keras ?
`bro.squeeze(8)` est la *quantization* après entraînement : symétrique, int8, une échelle par canal de sortie (aussi `bro.quantize`). `bro.squeeze(16)` ressemble à `model.half()`, mais le cerveau calcule toujours en `float32`. `bro.pretend_bigger_bites(4)` est l'*accumulation de gradients* (aussi `bro.gradient_accumulation`). `bro.budget()` (aussi `bro.estimate_memory`) n'a pas d'équivalent direct : PyTorch te parle de la mémoire quand il n'y en a plus. `sb.what_can_i_afford()` est aussi `sb.system_info()`.
:::

## Sous le capot

- [`efficiency/budget.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/efficiency/budget.py) : pour savoir ce que coûte une bouchée, smolbrain pousse **un seul** exemple de zéros dans le cerveau, comme pendant l'apprentissage, et compte chaque nombre créé en route. Puis il multiplie par la taille de la bouchée, et par 3 : chaque nombre gardé, son blâme, et les calculs entre les deux. Le 3, et les 5 nombres par poids pour un pas de `smart_steps`, ont été mesurés avec `tracemalloc`.
- [`efficiency/quantization.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/efficiency/quantization.py) : `Squeezed` est une sorte de `Numbers` qui garde ses nombres serrés. Lire `.data` les déplie. Le reste de smolbrain ne voit pas la différence.
- [`hardware/system.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/hardware/system.py) : la mémoire libre est demandée au système : `/proc/meminfo` sous Linux, `vm_stat` sous macOS, et une fonction de Windows lui-même sous Windows.
- [`training/trainer.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/trainer.py) : `pretend_bigger_bites` tient en quelques lignes. Le blâme est oublié une fois par groupe de bouchées, pas une fois par bouchée. La perte de chaque bouchée est multipliée par sa part du groupe avant de blâmer, pour que la somme soit le blâme d'une grosse bouchée.
- [`core/tensor.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/core/tensor.py) : les fonctions de blâme reçoivent maintenant leur calcul, `backward(out)`, au lieu de s'en souvenir. C'était la première fuite.

## À toi

**1.** Le cerveau à plat serré en 8 bits prend 100,3 Ko. Retrouve-le à la main. Ses couches : 784 entrées vers 128 neurones, puis 128 vers 10.

::: details Réponse
Les poids : 784 x 128 + 128 x 10 = 101 632 poids, 1 octet chacun : 101 632 octets. Les échelles : une par neurone, 128 + 10 = 138 échelles, en `float32` : 552 octets. Les biais ne sont pas serrés : 138 biais x 4 octets = 552 octets. Total : 101 632 + 552 + 552 = 102 736 octets, et 102 736 / 1 024 = **100,3 Ko**.

Presque tout, ce sont les poids. Les échelles coûtent un peu de place, mais elles laissent chaque neurone garder sa propre étendue.
:::

**2.** Le cerveau à plat a besoin de 199,5 Ko pour une bouchée de 32. Combien pour une bouchée de 4 096 ? Devine d'abord, puis demande `flat.budget(bite_size=4096)`.

::: details Réponse
4 096, c'est 128 fois 32, donc 128 x 199,5 Ko = 24,9 Mo :

```
brain "digits": memory needed to learn, in bites of 4096

  its numbers          101,770 numbers           397.5 KB
  their blame          one per number            397.5 KB
  smart_steps' memory  2 per number              795.1 KB
  one step             working it out              1.9 MB
  one bite of 4096     thinking, then blaming     24.9 MB
  the data             48,000 examples           143.7 MB
  total                                          172.1 MB

it fits: 2% of the 7.2 GB free on this computer.
```

Toujours petit à côté des données. Pour un cerveau à plat, la taille des bouchées compte à peine. Pour un cerveau qui voit, elle compte beaucoup.
:::

**3.** Serre le cerveau qui voit en 8 bits, après 3 tours d'apprentissage. Quelle taille fait-il, et a-t-il toujours raison aussi souvent ?

::: details Réponse
```python
sb.same_luck(0)
seeing = sb.Brain("digits that see")
seeing.thinks_with(
    sb.pattern_finder(8),
    sb.shrink(2),
    sb.pattern_finder(16),
    sb.shrink(2),
    sb.flatten(),
    64,
)
seeing.here_is_stuff(learning)
seeing.be_wrong_less(times=3, quiet=True)
seeing.prove_it(later)
seeing.squeeze(8)
seeing.prove_it(later)
```

```
right 11,705 times out of 12,000: 97.5%
(always answering 1 would be right 11.1% of the time)
brain "digits that see" squeezed to 8 bits: 107.7 KB -> 27.6 KB in memory.
right 11,701 times out of 12,000: 97.5%
(always answering 1 would be right 11.1% of the time)
```

27,6 Ko, et 4 réponses changées sur 12 000. Un cerveau qui lit les chiffres mieux que celui à plat, dans moins de place que cette page.
:::

## Récap

- `sb.what_can_i_afford()` dit ce que l'ordinateur a : mémoire, mémoire libre, cœurs.
- `bro.budget(data)` compte la mémoire que l'apprentissage va prendre, ligne par ligne, avant qu'il commence : les nombres, leur blâme, la mémoire des pas, un pas, une bouchée, les données. Il dit si ça rentre.
- Un cerveau qui voit a peu de poids mais de grandes cartes : ses bouchées coûtent cher. Bouchées plus petites, moins de mémoire.
- `bro.pretend_bigger_bites(16)` fait un pas toutes les 16 bouchées : les pas des grosses bouchées, la mémoire d'une petite. Un peu plus lent.
- `bro.squeeze(8)` garde chaque poids dans 1 octet au lieu de 4, avec une échelle par neurone : 4 fois plus petit, les mêmes réponses. `bro.squeeze(16)` : 2 fois plus petit. Un cerveau serré répond, mais n'apprend pas.
- `bro.fit_in("150KB")` serre juste assez.
- Sur le processeur, les nombres de 16 bits sont des centaines de fois plus lents pour calculer. On apprend en 32 bits, on serre après.

**La suite :** au chapitre 10, le cerveau apprend à **faire attention** : les mots deviennent des nombres, et chaque mot regarde les autres pour savoir ce qu'il veut dire. Le premier pas vers un cerveau qui écrit.
