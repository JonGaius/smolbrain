# 14. Plus vite

**Noms sérieux :** noyaux natifs (C), backends, vitesse d'inférence sur CPU.

Le chapitre 12 s'est fini sur une note lente : un cerveau serré en 4 bits mettait 14 secondes pour répondre à une question. Depuis le chapitre 1, tout tourne avec NumPy, et NumPy nous a bien servis. Ici, pour la première fois, ça ne suffit plus.

Dans ce chapitre, on trouve exactement où part le temps, et on le répare comme le font les vraies bibliothèques : avec quelques lignes de C, pour cet endroit-là et rien d'autre. Puis on vérifie que les réponses n'ont pas changé, au mot près.

**Tu vas apprendre :**

- comment trouver où un programme passe son temps, avant de changer quoi que ce soit ;
- pourquoi NumPy est rapide, et la seule chose qu'il ne sait pas faire vite ;
- comment smolbrain compile un fichier C sur ta machine, et l'appelle depuis Python ;
- quand le C est plus rapide que NumPy, et quand il ne l'est pas ;
- quand une carte graphique en vaut la peine, et comment smolbrain s'en sert.

## Où part le temps

Un cerveau serré en 4 bits garde deux nombres par octet, des nombres entiers de -7 à 7, avec une échelle pour chaque groupe de 32 (chapitre 12). NumPy ne sait pas multiplier ça : il multiplie des nombres `float32`. Alors avant chaque multiplication, smolbrain **déballe** la table : chaque octet devient deux nombres `float32`, multipliés par leur échelle.

Pour une table de SmolLM2, 576 lignes et 1 536 neurones, ça fait 884 736 nombres à déballer. Puis la multiplication elle-même. Quelle partie est lente ?

```python
import time
import smolbrain as sb
from smolbrain.efficiency import squeeze_numbers

def median_ms(f, n=30):
    times = []
    for _ in range(n):
        t = time.perf_counter(); f(); times.append(time.perf_counter() - t)
    return sorted(times)[n // 2] * 1000

sb.same_luck(0)
table = squeeze_numbers(sb.randn(576, 1536), 4)   # une table de SmolLM2, en 4 bits
x = sb.randn(1, 576)                               # un morceau de texte
unpacked = table.data
print(f"unpack and multiply: {median_ms(lambda: x @ table):.2f} ms")
print(f"unpack only:         {median_ms(lambda: table.data):.2f} ms")
print(f"multiply only:       {median_ms(lambda: x.data @ unpacked):.2f} ms")
```

```
unpack and multiply: 14.47 ms
unpack only:         10.16 ms
multiply only:       0.12 ms
```

La multiplication prend un dixième de milliseconde. Le déballage prend cent fois plus, et le reste sert à faire de la place pour la table déballée et à la remplir. Quand un cerveau écrit, il fait ça pour chaque table, à chaque morceau de texte : 99 % du temps sert à préparer les nombres, 1 % à s'en servir.

(`median_ms` lance une fonction 30 fois et garde le temps du milieu : les premiers essais sont souvent plus lents, et d'autres programmes gênent parfois.)

Mesure avant de changer quoi que ce soit. Deviner, c'est comme ça qu'on passe une semaine à rendre plus rapide la partie qui l'était déjà.

## Pourquoi NumPy ne sait pas le faire

NumPy est rapide parce que chacune de ses opérations est une boucle en C, sur toute une table d'un coup : `a * b` est une boucle, `a @ b` une boucle très soignée (elle s'appelle BLAS, et c'est des dizaines d'années de travail). Python dit seulement *quelle* boucle lancer.

Déballer, c'est plusieurs de ces boucles : prendre les moitiés basses des octets, les moitiés hautes, les mettre côte à côte, enlever 8, multiplier par les échelles. Chacune parcourt toute la table, et écrit une nouvelle table de nombres `float32`, quatre fois plus grosse que les octets. Puis `@` relit tout.

Ce qu'on voudrait, c'est une seule boucle qui fait tout d'un coup : prendre un octet, sortir ses deux nombres, les multiplier par `x`, les additionner, passer au suivant. Rien d'écrit, rien de lu deux fois. NumPy n'a pas cette boucle. En Python, elle ferait un pas de Python par nombre, 884 736 par table : bien plus lent que de déballer.

Alors on l'écrit en C.

## La boucle, en C

Voici le cœur, pour un seul morceau de texte (la version de smolbrain, dans [`backend/kernels.c`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/kernels.c), en fait plusieurs à la fois et accepte toutes les formes) :

```c
/* y = x @ table, table en 4 bits : deux nombres par octet, une échelle par groupe de 32 lignes. */
for (long start = 0; start < rows; start += 32) {
    memset(sums, 0, sizeof(float) * neurons);
    for (long i = start; i < start + 32 && i < rows; i++) {
        const uint8_t *row = codes + i * neurons / 2;
        for (long j = 0; j < neurons / 2; j++) {
            uint8_t byte = row[j];
            sums[2 * j]     += x[i] * (float)((byte & 15) - 8);   /* moitié basse */
            sums[2 * j + 1] += x[i] * (float)((byte >> 4) - 8);   /* moitié haute */
        }
    }
    for (long j = 0; j < neurons; j++)
        y[j] += sums[j] * scale[(start / 32) * neurons + j];   /* l'échelle, une fois par groupe */
}
```

Trois idées, et c'est tout :

- **Chaque octet est lu une fois.** `byte & 15` est sa moitié basse, `byte >> 4` sa moitié haute : les deux nombres, sans jamais les écrire nulle part.
- **L'échelle vient à la fin.** Les 32 lignes d'un groupe partagent une échelle : on additionne d'abord le groupe, et on multiplie par l'échelle une fois, au lieu de 32.
- **`x` avance ligne par ligne**, donc les octets sont lus dans l'ordre où ils sont rangés en mémoire. Les processeurs adorent ça : ils vont chercher la mémoire en avance, dans l'ordre.

En C, cette boucle tourne à la vitesse du processeur. Il n'y a pas de Python entre deux nombres.

## Choisir un moteur

Le code C est un **moteur** : il fait les calculs, et rien au-dessus ne le sait. smolbrain en a maintenant deux :

```python
import smolbrain as sb

print(sb.engine())
sb.run_on()
print(sb.engine())
```

```
numpy
smolbrain runs on: native
native
```

`sb.run_on()` (en français `sb.tourner_sur()`, en sérieux `sb.set_backend()`) choisit le meilleur moteur que cet ordinateur peut faire tourner : `"native"` (`"natif"`) s'il peut, `"numpy"` sinon. Tu peux en demander un : `sb.run_on("numpy")`, `sb.run_on("native")`. `sb.engine()` (`sb.moteur()`) dit lequel tourne.

La première fois, `native` prend quelques secondes : smolbrain **compile** `kernels.c` avec le compilateur C de ton ordinateur, et garde le résultat dans son dossier de cache. Les fois suivantes, il est déjà là.

Il y a un troisième moteur, `"gpu"` (`"carte_graphique"`), pour les cartes graphiques : c'est la fin de ce chapitre. Demande-le sur un ordinateur qui n'en a pas, et smolbrain dit ce qui manque :

```
NoGpuError: smolbrain can't use a graphics card here: CuPy is not installed
  try: an NVIDIA card with pip install smolbrain[gpu] (Google Colab has one), or sb.run_on("native") on the processor
```

## Le vrai cerveau

Même question, même SmolLM2 en 4 bits, deux moteurs :

```python
bro = sb.summon("smollm2-135m", quiet=True)
bro.squeeze(4)
for engine in ["numpy", "native"]:
    sb.run_on(engine)
    print(bro.talk_with("What is the capital of France?", weirdness=0, max_pieces=30))
```

```
brain "smollm2-135m" squeezed to 4 bits: 621.3 MB -> 87.6 MB in memory.
smolbrain runs on: numpy
The capital of France is Paris. It is the largest city in the European Union and the country's largest city. Paris is a hub for culture,
smolbrain runs on: native
The capital of France is Paris. It is the largest city in the European Union and the country's largest city. Paris is a hub for culture,
```

La même réponse, au mot près. Le temps, lui, n'est pas le même :

| | numpy | native |
|---|---|---|
| première fois | 156,0 s | 4,8 s |
| deuxième fois | 152,5 s | 5,4 s |

Environ 30 fois plus rapide, le même rapport que pour une table plus haut : il n'y a rien d'autre. La boucle d'écriture est la même, les couches sont les mêmes, seules les multiplications par des tables serrées ont changé.

Ces secondes ont été mesurées un jour chargé : d'autres programmes prenaient presque toute la mémoire de cet ordinateur, et le chapitre 12 avait mesuré 14 secondes avec NumPy un jour plus calme. C'est NumPy qui en souffre le plus, parce que pour chaque table, à chaque morceau, il demande 3,5 Mo de mémoire neuve pour déballer dedans. Le moteur natif n'en demande pas. Tes temps seront différents : lance-le et regarde.

## Quand le C perd

Avec un exemple, le C gagne de loin. Avec beaucoup ?

```python
for examples in [1, 4, 64]:
    x = sb.randn(examples, 576)
    for engine in ["numpy", "native"]:
        sb.run_on(engine, quiet=True)
        print(f"{examples:>3} examples, {engine:<6}: {median_ms(lambda: x @ table):6.2f} ms")
```

```
  1 examples, numpy :  22.44 ms
  1 examples, native:   0.61 ms
  4 examples, numpy :  22.89 ms
  4 examples, native:   1.86 ms
 64 examples, numpy :  26.59 ms
 64 examples, native:   7.77 ms
```

Regarde NumPy : 1 exemple ou 64, presque le même temps. Déballer coûte pareil quoi qu'il y ait après, et BLAS multiplie 64 exemples presque aussi vite qu'un seul : il est fait pour les grosses multiplications. Notre boucle C est simple : 64 exemples prennent 64 fois plus longtemps qu'un seul. Quelque part au-dessus d'une poignée d'exemples, la boucle simple perd contre BLAS.

Alors le moteur natif fait les deux. Jusqu'à 4 exemples (`SMALL` dans [`native.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/native.py)), il multiplie directement depuis les octets. Au-dessus, il déballe la table avec une seule boucle C, bien plus rapide que les plusieurs de NumPy, et laisse BLAS multiplier. C'est les 7,77 ms : déballer en C, multiplier avec BLAS.

Écrire, c'est un morceau à la fois : le premier chemin. Apprendre voit beaucoup de morceaux d'un coup : le second. Voici le QLoRA du chapitre 12, deux fois, avec chaque moteur :

```python
facts = [  # les trois faits sur bro, du chapitre 12
    ("Who is bro?", "bro is the brain of the smolbrain book. It learns by being wrong less."),
    ("What is smolbrain?", "smolbrain is a tiny deep learning library that reads like a book."),
    ("What does bro do when it is wrong?", "It finds who to blame, and becomes a bit less wrong."),
]
for engine in ["numpy", "native"]:
    sb.run_on(engine)
    sb.same_luck(0)
    small = sb.summon("smollm2-135m", quiet=True)
    small.learn_a_bit_more(facts * 4, times=2, fit_in="100MB")
    print(small.talk_with("Who is bro?", weirdness=0, max_pieces=30))
```

```
smolbrain runs on: numpy
brain "smollm2-135m" squeezed to 4 bits to fit in 100.0 MB: 621.3 MB -> 87.6 MB in memory.
round 1/2  wrong by 3.6842
round 2/2  wrong by 0.9122
bro is the brain of the smolbrain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain
smolbrain runs on: native
brain "smollm2-135m" squeezed to 4 bits to fit in 100.0 MB: 621.3 MB -> 87.6 MB in memory.
round 1/2  wrong by 3.6842
round 2/2  wrong by 0.9122
bro is the brain of the smolbrain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain brain
```

| | numpy | native |
|---|---|---|
| apprendre (2 tours) | 161,5 s | 117,4 s |
| répondre | 150,1 s | 5,5 s |

Exactement la même erreur, à la quatrième décimale, et la même réponse : deux tours ne suffisaient pas, il est resté coincé sur « brain » (le chapitre 12 faisait trois tours, avec plus d'exemples). Apprendre n'est qu'un peu plus rapide : l'essentiel de son temps part dans les grosses multiplications, que BLAS faisait déjà bien, et dans la recherche des coupables. Répondre est 27 fois plus rapide.

Savoir quand *ne pas* utiliser ton nouveau code, c'est la moitié du travail.

## Comment le C entre dans Python

Deux morceaux de la bibliothèque standard de Python font tout le travail :

- **`subprocess`** lance le compilateur, comme tu le ferais dans un terminal : `cc -O3 -std=c99 -shared -fPIC -o kernels-….so kernels.c`. `-shared` fabrique une *bibliothèque*, un fichier de fonctions compilées que d'autres programmes peuvent utiliser ; `-O3` demande au compilateur de faire de son mieux pour que ce soit rapide.
- **`ctypes`** ouvre cette bibliothèque et appelle ses fonctions. Les tables NumPy sont déjà rangées en mémoire comme de simples tableaux C : `ctypes` donne leur adresse à la fonction C. Rien n'est copié.

Le nom du fichier finit par une empreinte de `kernels.c` et du compilateur : change l'un des deux, et smolbrain compile une nouvelle bibliothèque au lieu d'utiliser une vieille.

Pas de compilateur, pas de moteur natif. smolbrain le dit, et continue avec NumPy :

```
smolbrain runs on: numpy (no native engine: no C compiler found (cc, gcc or clang))
```

Sur macOS, `xcode-select --install` te donne un compilateur ; sur Linux, `apt install gcc`. Demander `sb.run_on("native")` exprès, sans compilateur, est une erreur qui dit exactement ça.

## Et la carte graphique ?

Les cartes graphiques, c'est là que les gros cerveaux apprennent : des milliers de petits processeurs, qui multiplient tous en même temps. Alors pourquoi avoir passé tout un chapitre sur le processeur ?

Parce que smolbrain est fait pour des ordinateurs comme le tien, et la plupart n'en ont pas une qui serve ici. Et une carte graphique veut les nombres dans sa propre mémoire : pour un cerveau de 135 millions de nombres sur un portable, les y envoyer et les rapatrier coûte souvent plus que ce que le processeur y gagne. Le processeur que tu as est assez rapide, quand rien ne le gêne. C'est ce que ce chapitre a fait : on n'a pas acheté de la vitesse, on a arrêté d'en gaspiller.

Mais si tu as une carte NVIDIA, ou si tu en empruntes une (Google Colab en prête une gratuitement), smolbrain a un troisième moteur :

```python
import smolbrain as sb

sb.run_on("gpu")                  # d'abord : avant le cerveau et les données
train = sb.datasets.digits()
bro = sb.Brain("digits")
bro.thinks_with(sb.flatten(), 128, 64)
bro.answers(sb.one_of(10))
bro.be_wrong_less(train, times=5)
```

Il dit quelle carte il a trouvée, quelque chose comme :

```
smolbrain runs on: gpu (Tesla T4)
```

Le moteur, c'est **CuPy** : NumPy pour les cartes NVIDIA, les mêmes fonctions, avec les nombres gardés dans la mémoire de la carte. Donc `backend/gpu.py`, c'est le moteur NumPy avec `cupy` à la place de `np`, et trois différences :

- **les dés restent sur le processeur.** Les nombres au hasard sont tirés par NumPy, puis envoyés à la carte : `sb.same_luck(7)` donne le même cerveau sur tous les moteurs ;
- **tous les nombres doivent vivre au même endroit.** Ceux créés avant `sb.run_on("gpu")` restent dans la mémoire du processeur, et ne peuvent pas rencontrer ceux de la carte :

```
WrongThingError: these numbers live in two places: some in the processor's memory, some on the graphics card. they can't meet.
  try: sb.run_on("gpu") first, then make the brain and load the data
```

- **les fichiers et l'affichage passent par le processeur.** La carte n'a ni disque ni écran à elle.

Il ne vient pas avec smolbrain : `pip install smolbrain[gpu]` ajoute CuPy, et les bibliothèques CUDA dont il a besoin pour CUDA 12 ; `smolbrain[cuda13]` pour CUDA 13, ce qu'a Colab maintenant. Un seul CuPy à la fois : deux se cassent l'un l'autre, et smolbrain dit lequel enlever. `sb.run_on("gpu")` essaie la carte tout de suite, avec une petite multiplication : s'il manque une bibliothèque, tu le sais d'un coup, pas au milieu de l'apprentissage. Et `sb.run_on()` ne choisit jamais la carte tout seul : c'est toi qui la demandes.

Quand est-ce que ça vaut le coup ? Quand il y a beaucoup à multiplier d'un coup : de gros cerveaux, de grosses bouchées. Un petit cerveau qui apprend 32 exemples à la fois fait attendre la carte, qui patiente pendant que Python prépare la petite multiplication suivante. Sur la carte de Colab (une Tesla T4), le cerveau des chiffres du chapitre 8, 5 tours :

| | 32 exemples à la fois | 512 à la fois |
|---|---|---|
| `"native"` (processeur) | 38,5 s | 5,0 s |
| `"gpu"` (carte graphique) | 55,6 s | 3,3 s |

Avec de petites bouchées, la carte est plus lente que le processeur. Avec de grosses, elle gagne. Même cerveau, mêmes dés, et à 512 exactement le même score sur les deux : 96,86 %. `benchmarks/colab_gpu.ipynb` refait tout, sur Colab.

C'est aussi pourquoi `bro.use_smaller_numbers()` (des nombres en 16 bits, chapitre 9) économise de la mémoire mais pas du temps sur un processeur : les processeurs calculent les `float32` directement, avec des circuits spéciaux, et la plupart n'ont rien pour les `float16`. Les cartes graphiques, si : chez elles, 16 bits vont deux fois plus vite.

::: tip Tu viens de PyTorch, Keras ou Hugging Face ?
`sb.run_on("gpu")`, c'est `torch.set_default_device("cuda")` : tout ce qui est créé ensuite vit sur la carte. Contrairement à PyTorch, rien ne bouge tout seul : pas de `.to()`, tu choisis une fois, au début. `sb.run_on("native")`, c'est le même choix, pour le moteur sur le processeur. La multiplication native en 4 bits, c'est ce que font `bitsandbytes` ou les noyaux quantifiés de `llama.cpp` (les leurs sont bien plus travaillés, avec des instructions SIMD et plusieurs cœurs) ; notre format est du 4 bits simple avec une échelle pour 32, proche du `Q4_0` de `llama.cpp`. Compiler au premier usage, c'est ce que fait `torch.utils.cpp_extension.load`.
:::

## Sous le capot

- [`backend/kernels.c`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/kernels.c) : 110 lignes de C99 simple, sans bibliothèque. Déballer (8 et 4 bits) et multiplier depuis les octets serrés (8 et 4 bits).
- [`backend/native.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/native.py) : trouver un compilateur, compiler une fois dans le dossier de cache, charger avec `ctypes`. `NativeBackend` est le moteur NumPy avec deux méthodes remplacées (`unpack` et `times_squeezed`) : tout le reste est hérité.
- [`backend/gpu.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/gpu.py) : le moteur carte graphique, celui de NumPy avec `cupy` à sa place. Les tests le font tourner avec NumPy lui-même à la place de CuPy, sur les ordinateurs sans carte : il doit alors apprendre exactement comme le moteur NumPy.
- [`backend/__init__.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/__init__.py) : `run_on`. Changer de moteur garde les dés où ils étaient : `sb.same_luck(7)` donne les mêmes nombres sur les deux.
- [`efficiency/quantization.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/efficiency/quantization.py) : `x @ serree` demande au moteur, et les reproches remontent toujours jusqu'à `x`, donc QLoRA apprend. Prendre quelques lignes (`serree[mots]`, pour les vecteurs de mots) ne déballe que ces lignes.
- Les tests compilent les noyaux et les comparent à NumPy sur des tables aux formes pénibles (un nombre impair de neurones, des lignes qui ne remplissent pas le dernier groupe) : déballer doit donner exactement les mêmes nombres, multiplier les mêmes à l'arrondi près. Sur une machine sans compilateur, ils sont sautés.

## À toi

**1.** Fais comme s'il n'y avait pas de compilateur : lance `CC=nonsense python -c "import smolbrain as sb; sb.run_on(); sb.run_on('native')"`. Que fait chaque appel ?

::: details Réponse
```
smolbrain runs on: numpy (no native engine: nonsense didn't run: [Errno 2] No such file or directory: 'nonsense')
Traceback (most recent call last):
  ...
smolbrain.errors.NotFoundError: the native engine can't be built here: nonsense didn't run: [Errno 2] No such file or directory: 'nonsense'
  try: install a C compiler (macOS: xcode-select --install, Linux: apt install gcc), or keep sb.run_on("numpy")
```

`$CC` choisit le compilateur. `"auto"` veut dire « le mieux que tu peux » : il dit pourquoi le natif n'est pas possible, et continue avec NumPy. `"native"` veut dire « le natif, rien d'autre » : il ne peut pas, alors il s'arrête, et dit quoi installer. Même problème, deux réponses différentes, parce que tu as demandé deux choses différentes.
:::

**2.** Pour les tables en 8 bits, la boucle C multiplie par l'échelle une fois, tout à la fin. Pour les tables en 4 bits, une fois par groupe de 32 lignes. Pourquoi pas à la fin pour les deux ?

::: details Réponse
En 8 bits, chaque neurone a une seule échelle, pour toutes ses lignes (chapitre 9) : `x[0]·a·s + x[1]·b·s + … = (x[0]·a + x[1]·b + …)·s`. On additionne tout, on multiplie une fois.

En 4 bits, chaque groupe de 32 lignes a sa propre échelle (chapitre 12) : avec seulement 15 valeurs possibles, une seule échelle pour 576 lignes arrondirait les petits poids à 0. Des échelles différentes ne se sortent pas de la même somme : donc une somme par groupe, et une multiplication par groupe. Toujours 32 fois moins que de multiplier chaque nombre.
:::

**3.** `SMALL = 4` a été choisi sur un ordinateur. Trouve où le chemin direct arrête de gagner sur le tien.

::: details Réponse
`native.SMALL` peut changer pendant que smolbrain tourne : mets-le très haut, et le moteur natif multiplie toujours directement depuis les octets ; mets-le à 0, et il déballe toujours d'abord.

```python
from smolbrain.backend import native

sb.run_on("native", quiet=True)
for examples in [1, 2, 4, 6, 8, 12, 16]:
    x = sb.randn(examples, 576)
    native.SMALL = 1000   # toujours directement depuis les octets
    straight = median_ms(lambda: x @ table)
    native.SMALL = 0      # toujours déballer, puis BLAS
    unpack = median_ms(lambda: x @ table)
    print(f"{examples:>2} examples: straight {straight:5.2f} ms, unpack + BLAS {unpack:5.2f} ms")
```

Le chemin direct grandit à chaque exemple ; déballer + BLAS bouge à peine. Là où les deux lignes se croisent, c'est ton `SMALL`. Quand on a écrit ce chapitre, à un moment calme, le chemin direct perdait quelque part entre 4 et 8 exemples : smolbrain garde 4, bien en dessous.

À un moment chargé, essaie aussi : les nombres sautent tellement que l'essai ne dit rien. C'est une leçon aussi. Avant de croire un temps, lance-le deux fois.
:::

## Récap

- Mesurer d'abord : pour un cerveau en 4 bits qui écrit un morceau à la fois, déballer, c'était presque tout le temps.
- NumPy lance une boucle C par opération, sur des tables entières. Quand un travail en demande plusieurs collées ensemble, une seule boucle écrite à la main peut faire bien mieux.
- `sb.run_on()` (`sb.tourner_sur()`) choisit le moteur : `native` (NumPy, plus du C pour les tables serrées, compilé une fois sur ta machine), ou `numpy`. Les mêmes réponses, au mot près.
- Pour un à quatre exemples, le C multiplie directement depuis les octets. Au-delà, le C déballe et BLAS multiplie : savoir quand *ne pas* utiliser ton nouveau code, c'est la moitié du travail.
- `sb.run_on("gpu")` utilise une carte graphique NVIDIA, à travers CuPy (`pip install smolbrain[gpu]`). Demande-la en premier, avant le cerveau et les données. Elle paie pour les grosses multiplications, pas pour les petits cerveaux.

**La suite :** le livre a atteint son but, un cerveau qui parle et apprend sur un portable. Les chapitres bonus essaient d'autres sortes de cerveaux. Au chapitre 15, un cerveau apprend à recopier ce qu'on lui donne en passant par un milieu étroit, et découvre tout seul ce qui compte dedans.
