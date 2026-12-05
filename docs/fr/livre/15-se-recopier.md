# 15. Se recopier

*Un chapitre bonus : d'autres sortes de cerveaux.*

**Noms sérieux :** **autoencodeur**, **autoencodeur variationnel (VAE)**, espace latent, détection d'anomalies, suréchantillonnage (upsampling).

Jusqu'ici, chaque cerveau a appris avec des exemples *et leurs réponses* : ce chiffre est un 7, cette maison coûte tant, après « To be or not to » vient « be ». Quelqu'un a dû écrire les réponses.

Dans ce chapitre, la réponse, c'est l'exemple lui-même. Un cerveau apprend à recopier ce qu'il voit. Ça a l'air inutile, jusqu'à ce qu'on le fasse recopier à travers un passage étroit : alors il doit trouver, tout seul, les quelques nombres qui disent ce qui compte. Personne ne lui dit ce qu'est un 7, et il le découvre quand même. Et avec un petit changement au milieu, il se met à inventer des chiffres que personne n'a jamais dessinés.

**Tu vas apprendre :**

- comment un cerveau apprend sans réponses, en se recopiant (un **autoencodeur**) ;
- ce qu'un milieu étroit l'oblige à apprendre ;
- comment un copieur repère ce qui ne ressemble pas au reste ;
- comment un **milieu flou** permet à un cerveau de **rêver** de nouveaux exemples (un **VAE**) ;
- comment agrandir des images à nouveau, avec `unshrink`.

## Un cerveau qui recopie

```python
import smolbrain as sb

digits = sb.datasets.digits().pick(range(10000))
later = sb.datasets.digits(test_set=True).pick(range(1000))

sb.same_luck(0)
copier = sb.Brain("copier")
copier.thinks_with(sb.flatten(), 128, 16, 128)
copier.answers(sb.itself())
copier.be_wrong_less(digits, times=10)
```

```
brain "copier" looks at 28 x 28 images (from the digits data)
round  1/10  wrong by 0.0502
round  2/10  wrong by 0.0397
round  3/10  wrong by 0.0379
round  4/10  wrong by 0.0371
round  5/10  wrong by 0.0364
round  6/10  wrong by 0.0359
round  7/10  wrong by 0.0356
round  8/10  wrong by 0.0353
round  9/10  wrong by 0.0350
round 10/10  wrong by 0.0347
```

`sb.itself()` (en français `sb.lui_meme()`) dit ce que le cerveau répond : l'exemple lui-même. Sa dernière couche a 784 neurones, un par pixel, entre 0 et 1 comme les pixels, et le juge est `squared_error` : à quelle distance chaque pixel de la copie est de l'original. Les réponses des chiffres (7, 2, 1...) sont là, mais le cerveau ne les regarde jamais.

Regarde le milieu : 784 pixels entrent, deviennent 128 nombres, puis **16**, puis 128 à nouveau, puis 784. Chaque chiffre doit passer par 16 nombres. Le cerveau ne peut pas recopier les pixels un par un : il doit trouver 16 nombres qui en disent assez sur un chiffre pour le redessiner.

Ses copies sont-elles bonnes, sur des chiffres qu'il n'a jamais vus ?

```python
print(copier.how_wrong(later))
sb.peek(later, 4)
sb.peek(copier.copies_of(later), 4)
```

```
0.03655040264129639
digits: 1,000 examples of 28 x 28 images, answers one of 10 choices


                                         ==*@@+-
                                       *@@@@@@@@=                             -@=                        .@@@=
      -#*+:.                          -@@#.  =@@+                            :@@                       =#@@@@*=:
      %@@@@@@%@@@@%@@+                 ..   =@@@:                            #@:                      *@@@@@@@@@@
           .: ::::-@@=                     +@@%:                            -@%                     .%@@@@@+-:+@@@=
                 +@@-                    .%@@*                             :%@-                     .@@@#.     =@@@.
                +@@:                    -@@@+                              *@*                      +@@        =@@@*
               =@@:                    +@@@+                              =@%                       %@@      +@@@@%.
             .%@%:                     @@@:....   ...++++                 %@+                       %@@--%@@@@@@@*
            .@@%.                      @@@@@@@@@@@@@@@@@@=               +@@:                       =@@@@@@@@@@@+
           +@@=                         ====*@@@+==.                     %@=                         :+@@@@@@=
          =@@@:
          =@#.
            -> 7                           -> 2                           -> 1                           -> 0
copies of digits: 1,000 examples of 28 x 28 images, answers one of 10 choices


                                         .    .                                                               ..
                                     .:-+%%%%#*=.                           .-+*:                        .-#%@%#-.
        --=---:=++*-:.               .+#%@@@@%##=.                         .:*#+:                       :+%@@@@%+-
    .*##@@%%%%@@%@@@=:              .:*###+===*#=.                         .:##-                      .-+%@@#++***:
     .:---==-:...+@@-                .:----:-+##-.                         .#%*                      .-#%%#=:..-*%+.
                .%@#                  .....+#%%*-                          -@%:                     :*%@%+:  ..+%@%:
              .-%@*.                    .=*%%%%*+:                        .%@*.                    .#@@%-.   .-#@@%-
             .:#@%+.                   .-*%%%*+**==-:.                    *@%:                     *%@@+.   .-*%@@*.
             -%@@+                    .-+#%%#==+#%@%%#-:                 :#@=.                     *%@@*:.:-*%@@@*.
            :%@@=                     .:=#@@%##%%@%%#+-.                .*#+:                      :%@@@@%%%%@@#-.
           -#@@*                        .:-+*#%#*-::..                 .-**+:                       .-#@@@%%*-.
          =%%%*.                                                       .:::.
          .+**:
            -> 7                           -> 2                           -> 1                           -> 0
```

`copies_of` (aussi `reconstruct`, en français `copies_de`) donne la copie de chaque exemple par le cerveau, sous forme de données avec les mêmes réponses, à mettre à côté de l'original. Le 7, le 1 et le 0 sont nets ; le 2 est flou, mais c'est un 2. Flou, c'est à ça que ressemble une copie à travers 16 nombres : le cerveau a gardé la forme, et lâché les détails, comme l'épaisseur exacte de chaque trait.

C'est un **autoencodeur** : un *encodeur* (784 → 128 → 16) serre, un *décodeur* (16 → 128 → 784) desserre. Les 16 nombres du milieu, c'est son propre résumé d'un chiffre, dans des mots qu'il a inventés.

## Repérer l'intrus

Le copieur a appris à recopier des chiffres. Que fait-il avec autre chose, comme les vêtements du chapitre 8 ?

```python
clothes = sb.datasets.clothes(test_set=True).pick(range(1000))
print("digits", copier.how_wrong(later))
print("clothes", copier.how_wrong(clothes))
sb.peek(copier.copies_of(clothes), 4)
```

```
digits 0.03655040264129639
clothes 0.11904782056808472
copies of clothes: 1,000 examples of 28 x 28 images, answers one of: t-shirt, trousers, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot


        .:-:....                             .....
       :*#=-:::......                  .:-=*#@@@%#=-.                     .-=*##+-:.                   ..:=+**+-..
     ..-=-::....-==-.                 .:=*#%@@@%%%%#=.                 .=*#%%%%#*=-:.               .:=*%%%%%%#*=:.
    .:++=:....:.:+%%=:                .-+*#*+-::=#%%+:.              .:=*####+=::..                .:+*#%*+===+=-.
     =#*:. ....:=#@@*-.:.             .-==-:...:=#@%+:.              .:=***=:..:..                  :=*#*---=+=-:.
     *%=.    .-=*##*=:.--            .:---:::::-+#%%=..              .:-+##**++-:.                  .:-==####+=.
     +*=-=--=+*#*-:-+-:::.           .-======--+###*-..               .:=*######+.                    .-=#%%%#+:
     :#%%%%%#%@#+--+#*==-.         .:=*#*+==--=*%%#+:.                 .=**+=+#%#-                     :+**+*##+:
     .+#@@#*%@%#+--#@%*=:         .:=*##*=-==+*%%%#=-.                .:=+-..:*%%=.                   :-++::-*%#-.
      .===-----:-:=*##+:.         .-=*#%%%######%*+-:.                .-+*+++%@@%-                   .:++=--*%%%-
        .          .:--:.          .:-+*#%%%%#+=-::.                  .:+*#%@@@#-                   ..:+#%@@@@%=.
                     .                   ......                        .::---:.                       .-=+##+=:

       -> ankle boot                   -> pullover                    -> trousers                    -> trousers
```

Trois fois plus faux. Et regarde les copies : le pull ressemble à un 8, le premier pantalon à un 1 épais. Le copieur ne sait dessiner que des chiffres : quoi que tu lui montres, il dessine le chiffre le plus proche qu'il peut.

C'est une astuce utile. Apprends à un copieur à quoi ressemble la normale (des battements de cœur normaux, des paiements normaux, des pièces normales en sortie d'usine), et il les recopie bien. Quand soudain il recopie mal quelque chose, ce quelque chose n'est pas normal. Personne n'a eu à rassembler des exemples de tous les problèmes possibles. C'est la **détection d'anomalies**.

## Peut-il inventer ?

Le milieu a 16 nombres par chiffre. Et si on choisissait 16 nombres nous-mêmes, et qu'on laissait le décodeur les dessiner ?

```python
copier.dream()
```

```
WrongThingError: brain "copier" has no fuzzy middle to dream from. a plain middle has holes between the examples it saw: random numbers there give mush.
  try: build it with one: bro.thinks_with(..., sb.fuzzy_middle(8), ...), and bro.answers(sb.itself())
```

smolbrain refuse, et la raison vaut d'être comprise. Le copieur a rangé chaque chiffre quelque part dans ses 16 nombres, là où ça l'arrangeait. Rien ne demandait à ces endroits d'être proches les uns des autres, ou de remplir l'espace. Entre deux 7, il n'y a peut-être rien qu'il ait jamais appris à dessiner. Choisis 16 nombres au hasard, et tu tombes presque sûrement dans un tel trou.

## Un milieu flou

La solution, c'est de rendre le milieu **flou** :

```python
sb.same_luck(0)
dreamer = sb.Brain("dreamer")
dreamer.thinks_with(sb.flatten(), 256, sb.fuzzy_middle(8), 256)
dreamer.answers(sb.itself())
dreamer.be_wrong_less(digits, times=20)
```

```
brain "dreamer" looks at 28 x 28 images (from the digits data)
round  1/20  wrong by 0.0566
round  2/20  wrong by 0.0477
round  4/20  wrong by 0.0456
round  6/20  wrong by 0.0448
round  8/20  wrong by 0.0442
round 10/20  wrong by 0.0443
round 12/20  wrong by 0.0441
round 14/20  wrong by 0.0438
round 16/20  wrong by 0.0437
round 18/20  wrong by 0.0435
round 20/20  wrong by 0.0436
```

`sb.fuzzy_middle(8)` (`sb.milieu_flou(8)`) change deux choses, pendant que le cerveau apprend.

**Chaque chiffre devient un petit nuage.** Au lieu de 8 nombres, le milieu donne une *moyenne* et un *étalement* pour chacun de ses 8 nombres. Puis il choisit un point au hasard dans ce nuage, et c'est lui qui part vers le décodeur. Le même 7 atterrit à un endroit un peu différent à chaque fois, et le décodeur doit dessiner un 7 depuis n'importe où dans son nuage. Donc des points proches doivent vouloir dire des dessins proches : plus de trous à l'intérieur d'un nuage.

**Les nuages paient pour s'éloigner.** Chaque nuage est comparé au nuage habituel : moyenne 0, étalement 1. Plus il en est loin, plus il paie un coût en plus, ajouté à celui du juge. Alors tous les nuages se serrent autour du milieu, se chevauchent, et remplissent l'espace entre eux. Un point au hasard, choisi de la façon habituelle (autour de 0, étalement 1), tombe quelque part que le décodeur connaît.

Les deux tirent en sens contraire : bien recopier veut chaque chiffre loin des autres, dans un nuage minuscule ; le coût veut chaque nuage large et au milieu. C'est pour ça que « wrong by » s'arrête à 0.0436 : c'est le juge *plus* le coût. Quand il répond, le cerveau ne tire pas au hasard : il prend le milieu du nuage, et ses copies sont bonnes :

```python
print(dreamer.how_wrong(later))
```

```
0.02947862260043621
```

Mieux que le 0.0366 du copieur (il est aussi plus gros, et a appris plus longtemps).

## Des rêves

```python
sb.same_luck(1)
sb.peek(dreamer.dream(8), 8)
```

```
dreams: 8 examples of 28 x 28 images, answers one of: dream


          ..:::::.
         .:-=#@%*-.                      ...........                     ..:==++=-:.                   :+%%@@@@%*-.
        ..:=+#%%#=:                   ...:=+**##*+-:....                .:=++*###*-.                 =%@@@@@@@@@@@@#
         .-++***#*-.                 ..:-+*##**#%#-:....                .:=+=--+#+:.                .+%@@#+=:.:=%@@%+
         .-**#*#*+:.                 ..-=++---=+#+-.                    .:-==+#%#=.                 .=*:      -@@@@#=
         :+*#*#*++-.                 .:-+++---*%%+:.                    .:-*#@@#-.                    .:-=:-#@@@@%+.
        .-**+==++#+-.                .:-+****#%@%=:..                   .:+%@%+:.                      :*%@@@@@%=.
        .=++=::=#%*=-.               ..:=+***#%@#=:.                   .:*#@@#=.                    .:-+#%@@@@*.
      .:-+*+=++#%%*=:.               ....:-=++#%*-.                 ...-+*###=:.                  -*##%%%%@%%#*-.
      .:-+*%@@@%%#+:..                ...::--=**+:.                 .:-+*++++-:.                  :%@@@%##%#%%#*:
       .::=*%%#*=:.                    ..:--=++=-:.                 .-+#%##=-.                    .+%@@%%#*#+##=-
            ....                        ..--==--...                 ..-===:.                        .=---:.
                                          .....
          -> dream                       -> dream                       -> dream                       -> dream


                                                                       ..::----:..
                                          .:=***+-:.                 .::=+*##%##*=:..                   ..-++==-:..
    .::-===+++=++=:.                   .:=%@%%%%%%#=:..              .:-=++**#%%%#=:.                ..:=%@%%#*+-::..
   .-#%%%%%@@@%%%%#-.                 .:+%@%*=-=*##+-..              .:-=======*#%*:..              ..-#%@@%#**+=-::.
   .=++=:..:.::-*%#+.                 .=#%*:.. .=%@*-..             ..::::..::-=#@*-..            ...-#%%*+==-=-=+=-.
    .::.       =#%#=..                :+#+-:..-+#%%+:              ...:::...::-+##+-...            .-*%%*-::::--=++-.
    .::::...::=*#%*=:..              .:=+==++*#***+-.              .:-==-----==*#*=::..           ..=*#+-......:=++:..
     .::--=*#%%#%###*=::.            .:=++**####*+-.              :-*%%*===++#%%#*+=-:..          .:=*=:.     :-++=:.
      ...:+******+++*=:..            .:=+++++**##=:.             .-+%@#=-==*%@@%#*+=-:.           .-++:.   ..-***=:..
         ..:::--:::--:.              ..-+*+=+*##*-..             .:+#%%%%%%@@%#+==-::.            .:+*+-::-+###*-..
          .........:-:..              .:=+*####+-:.               .:=+*##*+=:.......               .-+*##%###+-.
          ..........:-:.                .:-===-:..                                                  .:--==-:..
          .  .      ..                                                                                     .
          -> dream                       -> dream                       -> dream                       -> dream
```

Huit chiffres que personne n'a dessinés. Certains sont clairement des chiffres, comme le 3 au bout de la première ligne, ou le 0 sur la deuxième. D'autres sont à mi-chemin entre deux chiffres, et tous sont flous : c'est à quoi ressemble un chiffre *en moyenne*, autour de ce point. Les vrais VAE sont plus gros, apprennent plus longtemps, et jugent avec plus de soin que pixel par pixel ; leurs rêves sont plus nets. L'idée est la même.

`bro.dream(nombre)` (aussi `sample`, en français `bro.rever()`) choisit `nombre` points au hasard de la façon habituelle, et les envoie à travers les couches qui suivent le milieu flou. C'est un **autoencodeur variationnel** (VAE).

## Une carte des chiffres

Qu'est-ce que le cerveau a mis dans son milieu ? Avec 8 nombres, c'est dur à voir. Avec 2, on peut dessiner une carte :

```python
sb.same_luck(0)
mapper = sb.Brain("mapper")
mapper.thinks_with(sb.flatten(), 256, sb.fuzzy_middle(2), 256)
mapper.answers(sb.itself())
mapper.be_wrong_less(digits, times=20, quiet=True)

x = later.inputs
with sb.no_blame():
    for layer in mapper.layers[:3]:   # aplatir, 256, le milieu flou
        x = layer(x)
places, labels = x.tolist(), later.right_answers()
for digit in range(10):
    mine = [p for p, label in zip(places, labels) if label == digit]
    across = sum(p[0] for p in mine) / len(mine)
    up = sum(p[1] for p in mine) / len(mine)
    print(f"{digit}: ({across:+.2f}, {up:+.2f})  {len(mine)} digits")
```

```
0: (+1.82, -0.22)  85 digits
1: (-1.70, -1.36)  126 digits
2: (-0.00, -0.33)  116 digits
3: (+0.46, -0.87)  107 digits
4: (+0.02, +1.40)  110 digits
5: (+0.32, -0.60)  87 digits
6: (+0.68, +0.54)  87 digits
7: (-0.89, +1.46)  99 digits
8: (+0.05, -0.68)  89 digits
9: (-0.22, +1.44)  94 digits
```

Pour chaque sorte de chiffre, l'endroit moyen où le cerveau l'a rangé. Rappelle-toi : il n'a jamais vu les réponses. Pourtant les 0 sont à droite, les 1 tout en bas à gauche. Et **les 4, les 7 et les 9 sont voisins**, en haut : tous les trois sont une longue tige plutôt droite avec quelque chose dessus. Les 3, les 5 et les 8, tout en courbes, sont ensemble juste sous le milieu.

C'est l'idée la plus profonde de ce chapitre : apprendre sans réponses (**apprentissage non supervisé**). Les réponses, il fallait que quelqu'un les donne. Les exemples seuls en disent déjà beaucoup.

## Avec des chercheurs de motifs : `unshrink`

Le chapitre 8 a montré que les chercheurs de motifs voient mieux les images que de simples neurones. L'encodeur peut s'en servir facilement : `pattern_finder`, `shrink`, et encore. Mais le décodeur doit aller dans l'autre sens, du petit au grand. C'est `unshrink` :

```python
sb.same_luck(0)
drawer = sb.Brain("drawer")
drawer.thinks_with(
    sb.pattern_finder(8, keep_size=True), sb.shrink(2),    # 28 x 28 -> 14 x 14
    sb.pattern_finder(4, keep_size=True), sb.shrink(2),    # 14 x 14 -> 7 x 7, 4 maps
    sb.unshrink(2), sb.pattern_finder(8, keep_size=True),  # 7 x 7 -> 14 x 14
    sb.unshrink(2), sb.pattern_finder(8, keep_size=True),  # 14 x 14 -> 28 x 28
)
drawer.answers(sb.itself())
drawer.be_wrong_less(digits.pick(range(2000)), times=5)
print(drawer.how_wrong(later))
print(drawer.weigh())
```

```
brain "drawer" looks at 28 x 28 images (from the digits data)
round 1/5  wrong by 0.0728
round 2/5  wrong by 0.0252
round 3/5  wrong by 0.0139
round 4/5  wrong by 0.0117
round 5/5  wrong by 0.0103
0.010113007389008999
brain "drawer": 1,261 numbers
  in memory: 4.9 KB (4 bytes per number: float32)
  on disk:   not kept yet. bro.keep("drawer.smol") keeps it
```

`unshrink(2)` (aussi `Upsample`, en français `agrandir`) fait de chaque pixel un carré de 2 x 2, tous pareils : 7 x 7 devient 14 x 14. Il n'apprend rien. Le chercheur de motifs qui le suit apprend à refaire des traits à partir de ces carrés. À la fin, le cerveau voit des cartes de 28 x 28, aussi grandes que le chiffre : `sb.itself()` le remarque, et sa dernière couche travaille pixel par pixel, un neurone qui transforme les 8 cartes de chaque pixel en un gris.

0.0101 avec 1 261 nombres, quand le copieur en avait besoin de 205 856 pour 0.0366. Les chercheurs de motifs sont aussi bons que ça avec les images. Mais sois juste avec le copieur : le milieu du dessinateur fait 7 x 7 x 4 = 196 nombres, pas 16. Un passage plus large, c'est un travail plus facile : l'exercice 2 montre à quel point.

::: tip Tu viens de PyTorch, Keras ou Hugging Face ?
`sb.itself()` (aussi `sb.autoencoder()`) prend l'entrée comme cible, avec un dernier `Linear` à la taille de l'entrée et une `Sigmoid` quand les entrées sont dans [0, 1], jugé par `MSELoss`. `fuzzy_middle(8)` est le milieu d'un VAE (`Reparameterize`) : deux couches `Linear` pour `mu` et `logvar`, `z = mu + exp(logvar / 2) * eps` à l'entraînement et `z = mu` pour répondre, et le terme KL ajouté à la perte. smolbrain divise le KL par le nombre de pixels, parce que son `squared_error` fait la moyenne sur les pixels : le même équilibre que la `somme` habituelle des erreurs au carré plus le KL. `dream(n)` (aussi `sample`) décode `n` points tirés de `N(0, 1)`. `unshrink` est `nn.Upsample(scale_factor=2, mode="nearest")` (Keras : `UpSampling2D`).
:::

## Sous le capot

- [`brain/outputs.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/outputs.py) : `Itself`. Il apprend la forme d'un exemple la première fois que le cerveau réfléchit, et choisit entre des pixels de 0 à 1 et des nombres quelconques la première fois qu'il apprend. Sa dernière couche, `Rebuild`, c'est des neurones suivis d'un changement de forme : tout d'un coup depuis une ligne de nombres, ou pixel par pixel depuis des cartes de la taille de l'image.
- [`layers/fuzzy.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/fuzzy.py) : le milieu flou, en quelques lignes. L'étalement est gardé comme le log de la variance, pour que n'importe quel nombre aille et que l'étalement ne soit jamais négatif. Le coût est `(variance + moyenne² - 1 - log variance) / 2`, pour chaque nombre : 0 exactement quand moyenne 0 et variance 1.
- [`layers/base.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/base.py) et [`training/trainer.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/trainer.py) : `also_wrong_by(cout)` permet à n'importe quelle couche d'ajouter son propre coût pendant l'apprentissage, et la boucle d'apprentissage l'ajoute à celui du juge. Tes propres couches peuvent s'en servir aussi.
- [`layers/pooling.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/pooling.py) : `unshrink` donne à chaque pixel deux directions en plus, de taille 1, et multiplie par un bloc de uns de taille 2 : le *broadcasting* fait la copie, et le blâme de chaque carré se rajoute dans son pixel.

## À toi

**1.** Le copieur recopie les vêtements 3 fois moins bien que les chiffres. Sers-t'en pour trouver les *chiffres* les plus étranges : les 4 chiffres de test qu'il recopie le moins bien. À quoi ressemblent-ils ?

::: details Réponse
```python
errors = [copier.how_wrong(later.pick([i])) for i in range(len(later))]
worst = sorted(range(len(later)), key=lambda i: -errors[i])[:4]
print(worst, [round(errors[i], 4) for i in worst])
sb.peek(later.pick(worst), 4)
sb.peek(copier.copies_of(later.pick(worst)), 4)
```

```
[998, 864, 514, 691] [0.101, 0.0905, 0.0877, 0.0866]
digits: 4 examples of 28 x 28 images, answers one of 10 choices


                                                                       #@:
                                           :--@@@@+                   :@@@                         .=#@@#:
          .-+%%%@###:                  =#@@@@@@@@@@@@#.              +@@@+                        -@@@@@@@@:
     -@@@@@@@@@@@@@@@.=++            .#@@@@@@@@@@@@@@@@-             +@@@      +@@@@@             #@@+   -@@#
     @@@@@@@@@#####%@@@@@           -@@@@@@%:   -*@@@@+              @@@      @@@@@@@+            #@@@#=:  *@-
     #@@@@@@@@@*@@@@@@+.            -@@@@@@@@@%%@%@#=:              +@@+    #@@@@::@@+             +@@@@@@@@@#%@@@@#
       .+@@@@@@@@@@%-                -*##@@@@@@@@%.                 +@@    +@@@: #@@@                .+*@@@@@@@@@@@#
           +@@@@@@@@@%                  -@@@@@@@@@@-                @@+    @@# @@@@@                      =@@@@@+
          #@@@@%%@@@@#                 :@@@%. =@@@@@*               +@#  :+@@@@@@@#                       =@@=%@@:
         +@@@@@@@@@@@                 =@@@#=...:@@@@%               +@@@@@@@@@@@#                          %@@@@@=
          #@@@@@#-:                    %@@@@@@@@@@@#.                 +#@@#++#@:                            #@@@@*
                                        :@@@@@+%-                                                             +=

            -> 8                           -> 8                           -> 6                           -> 8
copies of digits: 4 examples of 28 x 28 images, answers one of 10 choices


              ....::..                         ...                     ....::--:.                      .......
        ...::-==+*++=-:.               ...:-+#%%%*=:..                .:=+##%#*++-:.                 ..::--=---:.
       .:-=+**####*##*+-.             ..-+#%%%@@%%#*-.               .:=*##%#**###*=.               .:=+***++*+-:.
    ...:-=+*****+=+*#*=:.             .-+###*+--=*%#=..              :=++==-:::=*#%*:             ..:=+++*+++++-:
     ..:-=++=-:..-*%#+-:.             :-+*+-:::-+#%#-..             .-==::.   .:=#%#-..           ..:-===-:::-+*+:   .
     ..--=--::.:=#%%#=:..             :-=++====+*#%*:.             .:=-:......:-*#%#=:.            .:---::::=*##+:..
    ..-=+*+++*#%%%%*=:...            ..-=++++==*##*=.             .:***=--=+++*%#+=--:.            .-+++++*#%%%#=:....
   .:-+*####%@@@%%#=:....            .:+*++=---*%%*-.             :*@@%*++*#%%@%#*+=-:.           .:-+*%%%@@%%%%*=:::..
   .-+######%@%###*=-:...          ..:=**=--:-+%@%+-.            .-#@@@@#%@%@@@%%%*+-:.            :-=*##%@%*#%#*=:::..
   .-=*##***++=+*++-::..          ...-=*#%##*#%%@#=:.             :=*%@@@%%##***++=-:.             .::-=++=--===-:...
   ..:--------===--:...            ..:=+#@@@@%%*+-.                 ...::::::........                  ....  .::-::.
      .......:::::...                 ..:::---:.                                                              .....

            -> 8                           -> 8                           -> 6                           -> 8
```

Trois 8 et un 6, tous dessinés avec un stylo très épais. Le copieur a appris des chiffres aux traits ordinaires : un 8 épais est presque une tache, et sa copie est un 8 ordinaire, plus fin et plus pâle. Recopiés 2,4 à 2,8 fois moins bien que le chiffre moyen, ces quatre-là sont les plus étranges des 1 000. C'est comme ça qu'on nettoie des données : les pires copies sont les exemples inhabituels, et parfois des erreurs.
:::

**2.** Le milieu du copieur a 16 nombres. Essaie 2 et 64. À quel point se trompe-t-il sur des chiffres nouveaux, à chaque fois ?

::: details Réponse
```python
for width in [2, 64]:
    sb.same_luck(0)
    other = sb.Brain("copier")
    other.thinks_with(sb.flatten(), 128, width, 128)
    other.answers(sb.itself())
    other.be_wrong_less(digits, times=10, quiet=True)
    print(width, other.how_wrong(later))
```

```
2 0.06501705199480057
64 0.016187075525522232
```

2 nombres : 0.065 ; 16 : 0.037 ; 64 : 0.016. Plus le milieu est large, meilleures sont les copies, et moins le cerveau doit choisir ce qui compte. À 784, il pourrait recopier chaque pixel et n'apprendre rien du tout. Un milieu étroit, c'est tout l'intérêt : c'est ce qui oblige à résumer. Le dessinateur, avec son milieu de 196 nombres, avait un travail facile.
:::

**3.** Pourquoi `fuzzy_middle` prend-il le milieu du nuage quand le cerveau répond, et un point au hasard seulement pendant qu'il apprend ?

::: details Réponse
Pendant l'apprentissage, le hasard est tout l'intérêt : il oblige des points proches à vouloir dire des choses proches. Pour répondre, le hasard ne ferait que rendre la copie moins bonne, et différente à chaque fois : le même chiffre donnerait une copie un peu différente à chaque `copies_of`. Le milieu du nuage est la meilleure supposition du cerveau. `forget_on_purpose` (chapitre 6) fait pareil : au hasard pendant l'apprentissage, tout pour répondre.
:::

## Récap

- `bro.answers(sb.itself())` : la réponse, c'est l'exemple. Avec un milieu étroit, le cerveau doit trouver son propre résumé des données : un **autoencodeur**. `bro.copies_of(donnees)` montre ses copies.
- Pas besoin de réponses : le cerveau apprend tout seul à quoi ressemblent les données. Un copieur recopie mal ce qu'il n'a jamais vu : un détecteur de l'inhabituel.
- `sb.fuzzy_middle(8)` : chaque exemple devient un petit nuage, et les nuages paient pour rester près du milieu. Alors des points au hasard veulent dire quelque chose : `bro.dream(8)` invente. Un **VAE**.
- Avec deux nombres au milieu, le cerveau dessine une carte des chiffres, et range les 4, les 7 et les 9 ensemble sans qu'on le lui dise.
- `sb.unshrink(2)` agrandit les images, pour des décodeurs faits de chercheurs de motifs.

**La suite :** le chapitre 16 quitte les images. Certaines données sont une toile de liens : des amis, des pages web, des molécules. Un cerveau apprend à deviner qui est dans quel club, d'après ce que chaque élève aime *et* qui sont ses amis.
