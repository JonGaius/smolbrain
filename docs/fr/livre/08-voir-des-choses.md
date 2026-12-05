# 8. Voir des choses

**Noms sérieux :** **réseau de neurones convolutif (CNN)**, convolution, pooling, augmentation de données.

Le cerveau des chiffres du chapitre 6 a raison 95,4 % du temps. Pourtant, il n'a jamais vu un chiffre. `sb.flatten()` transforme chaque image en une ligne de 784 nombres, et à partir de là, le cerveau ne sait pas que le pixel 300 est juste à côté du pixel 301, ni juste au-dessus du pixel 328. Pour lui, une image est une liste, comme une ligne de tableau.

On sent le problème en déplaçant un chiffre de quelques pixels vers la gauche. Pour toi, c'est le même chiffre. Pour le cerveau, c'est une liste de nombres complètement différente.

Ce chapitre donne des yeux au cerveau.

**Tu vas apprendre :**

- pourquoi un cerveau qui lit les pixels un par un est pointilleux sur l'endroit où sont les choses ;
- comment un **chercheur de motifs** regarde de petits carrés d'une image, comme un œil ;
- comment **shrink** rend les images plus petites, en gardant l'essentiel ;
- à construire un cerveau qui voit, avec 4 fois moins de nombres, et qui fait mieux ;
- à **chambouler** des images exprès, pour que le cerveau s'habitue aux images en désordre ;
- à apprendre de tes propres images, rangées dans des dossiers.

On part, comme d'habitude, des chiffres :

```python
import smolbrain as sb

digits = sb.datasets.digits()
sb.same_luck(0)
learning, later = sb.split(digits, keep_for_later=0.2)
```

## Un cerveau qui ne voit pas

D'abord, le cerveau à plat du chapitre 6, exactement comme il était :

```python
flat = sb.Brain("digits")
flat.thinks_with(sb.flatten(), 128)
flat.here_is_stuff(learning)
flat.be_wrong_less(times=3)
flat.prove_it(later)
```

```
right 11,448 times out of 12,000: 95.4%
(always answering 1 would be right 11.1% of the time)
```

Maintenant, déplaçons les chiffres gardés pour plus tard. `sb.mess_with_it` (on en reparle plus bas) sait faire une copie en désordre d'un dataset : ici, chaque chiffre bouge de 3 pixels au plus, vers le haut ou le bas, la gauche ou la droite, au hasard. Rien d'autre ne change.

```python
sb.same_luck(0)
moved = sb.mess_with_it(shift=3, rotate=0, zoom=0).on(later)
sb.peek(moved, 4)
```

```
digits: 12,000 examples of 28 x 28 images, answers one of 10 choices


                                                                                                           :*@-
                                                                                                        .*@@@@@*@#***.
                +%@+                                                      =@#                           @@@@@@@@@@@@@-
              =@@@@=                                                     .%@.                          +@@@@@@#***#@@*
             *@@+ -                   :@@@@@@@@@@@@@@                    :@@                          .@@@@@*-    *@@*
            +@@:                      .%@%***=-- .=@@:                   +@+                         :%@@%-      -@@@.
           +@@=                                   #@@                   :@@:                         -@@@.      *@@@+
          :@@=                                  .%@@.                   :@%                          -@@@.    +%@@@+
          #@*                                  -@@%                     *@#                          -@@@@+=@@@@@#.
        .*@%.                                :@@@*                     :@@-                           :@@@@@@@@@=
        *@@.                                *@@-                       =@#                              =%@@#=.
       .@%                                -@@#                         *@=
                                        .@@@+
            -> 1                           -> 7                           -> 1                           -> 0
```

Toujours clairement un 1, un 7, un 1 et un 0. Un peu décentrés, comme des chiffres écrits par de vraies personnes, dans de vraies cases. Et le cerveau ?

```python
flat.prove_it(moved)
```

```
right 7,831 times out of 12,000: 65.3%
(always answering 1 would be right 11.1% of the time)
MemorizedItWarning: 96.9% right on what it learned from, 65.3% on new examples: it memorized instead of learning.
  try: more examples first: for images, sb.mess_with_it() makes more. then forget_on_purpose(0.2), or a smaller brain
```

De 95,4 % à 65,3 %, pour 3 pixels. Et smolbrain dit qu'il a appris par cœur. Il n'a pas tort : le cerveau n'a pas appris à quoi ressemble un 7, il a appris **où** est d'habitude l'encre d'un 7. Chacun de ses 100 352 poids est attaché à un pixel précis. Déplace l'encre, et les poids regardent au mauvais endroit.

## Un motif, à la main

Comment *toi*, tu reconnais un 7 ? Tu ne vérifies pas le pixel 300, puis le pixel 301. Tu vois un trait couché en haut, et un trait debout penché en dessous. Des traits, des coins, des courbes : de petits **motifs**, où qu'ils soient.

Cherchons un motif à la main : un trait debout. Voici une minuscule image de 5 x 5 qui en a un :

```python
standing = sb.numbers([
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
    [0, 0, 1, 0, 0],
])
```

Et voici le motif, un carré de 3 x 3 nombres. Il dit : « clair dans la colonne du milieu (2), sombre de chaque côté (-1) » :

```python
pattern = sb.numbers([
    [-1, 2, -1],
    [-1, 2, -1],
    [-1, 2, -1],
])
```

Pour le trouver, on regarde chaque carré de 3 x 3 de l'image. `windows(3)` (les fenêtres) les découpe tous d'un coup. Elle veut un lot d'images avec leurs *cartes* (les couleurs) en dernier, donc on donne d'abord à l'image la forme (1 image, 5, 5, 1 carte) :

```python
squares = standing.reshape(1, 5, 5, 1).windows(3)
squares.shape   # (1, 3, 3, 3, 3, 1)
```

1 image, 3 x 3 endroits où un carré tient (un carré de 3 x 3 tient à 3 endroits sur une ligne de 5), et à chaque endroit, un carré de 3 x 3, avec 1 carte. Maintenant, à chaque endroit, on mesure à quel point le carré ressemble au motif : on les multiplie, nombre par nombre, et on additionne tout.

```python
found = (squares.reshape(3, 3, 3, 3) * pattern).sum(axis=(2, 3))
found
```

```
numbers([[-3.,  6., -3.],
         [-3.,  6., -3.],
         [-3.,  6., -3.]])
```

Une **carte** de l'endroit où est le motif. Au milieu, 6 : le trait est exactement là. De chaque côté, -3 : le trait est à côté, dans la partie sombre du motif. Le même motif sur un trait couché :

```python
lying = standing.T
found = (lying.reshape(1, 5, 5, 1).windows(3).reshape(3, 3, 3, 3) * pattern).sum(axis=(2, 3))
```

```
numbers([[0., 0., 0.],
         [0., 0., 0.],
         [0., 0., 0.]])
```

Rien, nulle part : chaque carré a autant de clair sur les côtés qu'au milieu. Ce motif voit les traits debout, et seulement eux.

Et le trait peut être n'importe où : le motif glisse sur toute l'image, donc il trouve le trait dans n'importe quelle colonne. C'est exactement ce qui manquait au cerveau à plat.

## Un chercheur de motifs

`sb.pattern_finder` fait exactement ça, avec deux différences : il a **beaucoup** de motifs, et il les **apprend**, au lieu que tu les écrives.

```python
sb.pattern_finder(32, size=3)
```

32 motifs de 3 x 3 pixels. Chacun glisse sur l'image et donne sa propre carte. Un chiffre de 28 x 28 entre, et 32 cartes de 26 x 26 sortent (un carré de 3 x 3 tient à 26 endroits sur une ligne de 28). Comme les neurones, chaque motif ajoute ensuite un biais, et passe par une activation (`ignore_negatives` par défaut) : seuls les endroits où le motif a été trouvé restent.

Combien de nombres apprend-il ? Chaque motif a 3 x 3 = 9 nombres, plus un biais : 10. Pour 32 motifs, **320**. Une couche de 32 neurones sur la même image en apprendrait 784 x 32 + 32 = **25 120**. Pourquoi si peu ? Parce qu'un motif est le même à chaque endroit. Un neurone apprend un poids différent pour chaque pixel ; un motif apprend 9 nombres, et les utilise partout. Apprendre « un trait debout » une seule fois, et pas une fois par colonne, c'est toute l'astuce.

Son nom sérieux est une **convolution** (`Conv2d` dans PyTorch, `Conv2D` dans Keras), et les motifs s'appellent des **filtres** ou des **noyaux** (*kernels*). Il a quelques réglages :

- `size=5` : des motifs plus grands, de 5 x 5 ;
- `step=2` : faire glisser le motif de 2 pixels à la fois, pour des cartes 2 fois plus petites (le nom sérieux est *stride*) ;
- `keep_size=True` : ajouter d'abord un bord de zéros autour de l'image, pour que les cartes aient la même taille que l'image (*padding*).

Après un premier chercheur de motifs, la couche suivante reçoit 32 cartes au lieu d'une image. Un deuxième chercheur de motifs les regarde toutes à la fois : ses motifs font 3 x 3 x 32. La première couche trouve des traits ; la deuxième trouve des traits qui se rencontrent, c'est-à-dire des coins et des courbes. Couche après couche, des motifs de motifs.

## Shrink

Après un chercheur de motifs, un grand nombre veut dire « le motif est ici ». Mais le pixel exact compte rarement : « par ici » suffit. `sb.shrink(2)` (rétrécir) découpe chaque carte en carrés de 2 x 2 et ne garde que le plus grand nombre de chacun :

```python
maps = sb.numbers([
    [1, 5, 2, 0],
    [3, 4, 8, 1],
    [0, 0, 1, 1],
    [2, 0, 0, 6],
])
sb.shrink(2)(maps.reshape(1, 4, 4))
```

```
numbers([[[5., 8.],
          [2., 6.]]])
```

La carte est 2 fois plus petite dans chaque sens, donc 4 fois moins de nombres, et chaque motif est toujours là, un peu moins précisément placé. Ça rend le cerveau moins pointilleux sur l'endroit où sont les choses, et ça donne moins à regarder aux couches suivantes. Il n'apprend rien. Si une taille ne se divise pas juste, la dernière ligne et la dernière colonne sont laissées de côté : 13 x 13 devient 6 x 6.

Son nom sérieux est le **max pooling** (`MaxPool2d`). Au chapitre 2, `max` donnait tout son blâme au gagnant. C'est pareil ici : seul le plus grand nombre de chaque carré est blâmé, puisque les autres n'ont pas compté.

## Un cerveau qui voit

On assemble tout. Deux chercheurs de motifs, chacun suivi d'un shrink, puis le `flatten` et les neurones habituels :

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
bro.be_wrong_less(times=3)
bro.show_me_inside()
```

```
brain "digits that see": looks at 28 x 28 images, answers one of 10 choices

     layer                                                        gives         numbers
  1  pattern_finder(8, size=3, inputs=1, then=ignore_negatives)   26 x 26 x 8        80
  2  shrink(2)                                                    13 x 13 x 8         0
  3  pattern_finder(16, size=3, inputs=8, then=ignore_negatives)  11 x 11 x 16    1,168
  4  shrink(2)                                                    5 x 5 x 16          0
  5  flatten()                                                    400                 0
  6  neurons(64, inputs=400, then=ignore_negatives)               64             25,664
  7  neurons(10, inputs=64, then=None)                            10                650

  27,562 numbers to learn, 107.7 KB
  judged by surprise, learns like smart_steps
```

Suis les formes dans la colonne « gives » (ce que la couche donne). Un chiffre de 28 x 28 devient 8 cartes de 26 x 26 (couche 1), rétrécies en 13 x 13 (couche 2). Le deuxième chercheur de motifs regarde ces 8 cartes à la fois et donne 16 cartes de 11 x 11, rétrécies en 5 x 5 (13 ne se divise pas par 2 : la dernière ligne et la dernière colonne sont laissées de côté). Puis `flatten` : 5 x 5 x 16 = 400 nombres, bien moins que les 784 pixels du départ, et chacun veut dire quelque chose comme « ce genre de coin, par là ».

Compte les nombres à apprendre : la couche 1 a 8 motifs de 3 x 3 x 1, plus 8 biais, donc 80. La couche 3 a 16 motifs de 3 x 3 x 8, plus 16 biais : 1 168. En tout, **27 562** nombres. Le cerveau à plat en avait **101 770** : presque 4 fois plus. Le petit cerveau est-il moins bon ?

```python
bro.prove_it(later)
bro.prove_it(moved)
```

```
right 11,705 times out of 12,000: 97.5%
(always answering 1 would be right 11.1% of the time)
right 9,970 times out of 12,000: 83.1%
(always answering 1 would be right 11.1% of the time)
MemorizedItWarning: 98.3% right on what it learned from, 83.1% on new examples: it memorized instead of learning.
  try: more examples first: for images, sb.mess_with_it() makes more. then forget_on_purpose(0.2), or a smaller brain
```

Meilleur sur les deux : 97,5 % au lieu de 95,4 % sur les chiffres habituels, et 83,1 % au lieu de 65,3 % sur les chiffres déplacés. Moins de nombres, de meilleures réponses : parce que ses nombres servent à des motifs, pas à des pixels.

Les chiffres déplacés le gênent quand même. Deux shrinks pardonnent un pixel ou deux, pas trois. On règle ça dans un instant.

::: tip C'est plus long
Moins de nombres, mais plus de travail : chaque motif est mesuré à chaque endroit, dans chaque image. Ici, un tour prend environ 7 fois plus de temps que pour le cerveau à plat (moins d'une minute sur un portable). Peu de nombres à garder, beaucoup de multiplications à faire : on revient sur ce compromis au chapitre 9.
:::

## Que voit-il ?

`bro.what_it_sees(image)` (ce qu'il voit) montre les cartes du premier chercheur de motifs pour une image. Clair veut dire « mon motif est ici » :

```python
bro.what_it_sees(later.example(0))
```

```
layer 1, pattern_finder(8, size=3, inputs=1, then=ignore_negatives): 8 maps of 26 x 26. bright = its pattern is there.


                 -+=                           --                                                       .
                ..*@:                        #@#-                                                     -:
              .    =                       +%-                                                      -+.
                                          =:                                                       +#.  .
              .=                         =                                                        =%-
             .:                         -.                                                       =@.
            .-                         :                                                         @#
            =:                         :                                                        #@
           :-                         -                                                        *%
          ::                         -                                                        +%
         .-                                                                                   @+
                                                                                               .
          map 1                        map 2                        map 3                        map 4


                :%=                                                         .
              -%@%                                                        *+                            *-
             #@:                                                        @*                            %@++
            *=                                @+:                      #                            .@%
           #.                                                         #                             #*
          +-                                .                        +                             #%
         -:                                                         :                             +#
        .=                                                          -                            -*
       .+                                                          +                            :%-
       *.                               .:                        *                            .%+
       .                            +@: :                                                      ==
                                    @*-:
          map 5                        map 6                        map 7                        map 8
```

L'image est un 1 penché. Certains motifs s'allument tout le long du trait, d'autres seulement le long d'un de ses côtés, et la carte 6 à peine, près de son extrémité du bas. Personne ne leur a dit de chercher des bords : ils sont partis de nombres au hasard, et l'apprentissage en a fait des chercheurs de bords, parce que les bords aident à distinguer les chiffres. Tous les cerveaux qui voient, même les énormes, apprennent des motifs comme ceux-là dans leur première couche.

Pour voir une couche plus loin, donne sa position, comme dans `show_me_inside` : `bro.what_it_sees(later.example(0), layer=3)`.

## Chambouler

Le cerveau ne voit que des chiffres bien centrés, parce que le dataset a été fait comme ça. Il n'a donc jamais appris qu'un chiffre décalé de 3 pixels est toujours le même chiffre. Le remède est simple : lui montrer des chiffres décentrés **pendant qu'il apprend**.

`sb.mess_with_it()` (« chamboule-le ») est une couche qui fait ça. Mets-la en premier :

```python
sb.same_luck(0)
tough = sb.Brain("tough digits")
tough.thinks_with(
    sb.mess_with_it(),
    sb.pattern_finder(8),
    sb.shrink(2),
    sb.pattern_finder(16),
    sb.shrink(2),
    sb.flatten(),
    64,
)
tough.here_is_stuff(learning)
tough.be_wrong_less(times=3)
tough.prove_it(later)
tough.prove_it(moved)
```

```
right 11,695 times out of 12,000: 97.5%
(always answering 1 would be right 11.1% of the time)
right 11,453 times out of 12,000: 95.4%
(always answering 1 would be right 11.1% of the time)
```

Pendant l'apprentissage, chaque image est déplacée de 2 pixels au plus, tournée de 10 degrés au plus, et agrandie ou rapetissée de 10 % au plus, au hasard, à chaque fois qu'elle est vue. À chaque tour, le cerveau voit de nouvelles versions des mêmes 48 000 chiffres : plus d'exemples, gratuitement. Quand il répond (`guess`, `prove_it`), la couche ne fait rien : les vraies images ne sont pas touchées.

| Cerveau | Nombres | Chiffres habituels | Chiffres déplacés |
|---|---|---|---|
| à plat (chapitre 6) | 101 770 | 95,4 % | 65,3 % |
| qui voit | 27 562 | 97,5 % | 83,1 % |
| qui voit, et chamboulé pendant l'apprentissage | 27 562 | 97,5 % | **95,4 %** |

Plus d'alerte « par cœur » : déplacé de 3 pixels, le cerveau endurci est aussi bon que le cerveau à plat sur des chiffres parfaits. Il n'a jamais vu de chiffre déplacé de 3 pixels (2 au plus), mais les rotations et les zooms déplacent aussi les pixels, et les motifs pardonnent le reste. Son nom sérieux est l'**augmentation de données** (*data augmentation*).

Les réglages : `shift` (des pixels), `rotate` (des degrés), `zoom` (une part), et `flip=True` pour aussi retourner la moitié des images de gauche à droite. Choisis-les pour qu'une image chamboulée garde la même réponse. Un chat retourné reste un chat. Un 7 tourné de 90 degrés n'est plus un 7 (l'exercice 3 essaie de retourner des chiffres).

::: tip `.on()` pour tester, la couche pour apprendre
`sb.mess_with_it(...).on(data)` chamboule une copie d'un dataset, une fois, et la renvoie : c'est comme ça qu'on a fait `moved`. Dans un cerveau, la couche chamboule chaque bouchée, seulement pendant l'apprentissage. Le premier sert à tester, le second à apprendre.
:::

## Tes propres images

Tes images ne sont pas dans `sb.datasets`. Ce sont des fichiers, dans des dossiers. smolbrain les lit si elles sont rangées comme ça, un dossier par réponse :

```
pets/
    cat/   1.png  2.png  3.png ...
    dog/   1.png  2.png ...
```

Pour essayer sans dessiner 100 chiffres, on écrit d'abord quelques-uns des nôtres en fichiers. `sb.to_folder` (vers un dossier) écrit les images d'un dataset en fichiers PNG, un dossier par réponse :

```python
sb.to_folder(later.pick(list(range(100))), "some_digits")
```

Ça fait les dossiers `some_digits/0` à `some_digits/9`, avec des fichiers comme `01.png`, `34.png`... (le numéro est la position dans le dataset). Ouvre-en un avec n'importe quelle visionneuse : c'est une vraie image de 28 x 28. Maintenant, relisons-les :

```python
mine = sb.from_folder("some_digits")
sb.peek(mine, 4)
```

```
some_digits: 100 examples of 28 x 28 images, answers one of: 0, 1, 2, 3, 4, 5, 6, 7, 8, 9


                                                                             =%@:
            :*@-                                                          +@@@@@=                    -      -++++
         .*@@@@@*@#***.                  -#@@@+...                       +@@@@@@+                   #%. +%@@@@@@@@-
         @@@@@@@@@@@@@-              .#@@@@@@@@@@@@#.                  -@@@%:.*@@%:                *@@%@@%*-.  .+@@@.
        +@@@@@@#***#@@*            .#@@@@+. .=  .=@@%:                +@@@=   .:%@@+              .@@@@+         .%@+
       .@@@@@*-    *@@*            =@@%-          .%@%               *@@*        +@@:            =@@#.            -@@
      :%@@%-      -@@@.            *@@-            %@%              +@@=          =@*            **@:             +@%
      -@@@.      *@@@+             .#@@@%=        .#@@%             +@%.          :@@.            +@+           .*@@-
      -@@@.    +%@@@+                =@@@@@@@@@@@@@@@%:             +@@%+:   :::*@@@%.            -@@@=:::::+*@@@@@-
      -@@@@+=@@@@@#.                   .-*%@@@@@@@%=.                +@@@@@@@@@@@@@#.              .%@@@@@@@@@@@#:
       :@@@@@@@@@=                                                      :+++@*++.                     -+++++=.
         =%@@#=.

            -> 0                           -> 0                           -> 0                           -> 0
```

Les noms des dossiers sont devenus les réponses, par ordre alphabétique, et les images sont rangées dans le même ordre (c'est pour ça que les 4 premières sont des zéros : `bro.be_wrong_less` mélange de toute façon). Le cerveau les reconnaît-il ?

```python
bro.prove_it(mine)
```

```
right 98 times out of 100: 98.0%
(always answering 4 would be right 15.0% of the time)
```

Quelques choses à savoir :

- **La taille.** Un cerveau a besoin d'images d'une seule taille. Si les tiennes sont différentes, `sb.from_folder("pets", size=(64, 64))` les étire toutes en 64 x 64. Sans `size`, des images de tailles différentes donnent une erreur qui le dit.
- **Les couleurs.** Si toutes les images sont grises, tu obtiens des images grises, `(hauteur, largeur)`. Si l'une a des couleurs, tu obtiens des couleurs, `(hauteur, largeur, 3)` : rouge, vert, bleu. `colors=1` ou `colors=3` décide à ta place.
- **Les sortes de fichiers.** smolbrain lit les PNG tout seul. Pour les JPEG et les autres, il demande à Pillow, la bibliothèque d'images de Python : `pip install pillow`. Sans elle, l'erreur le dit.
- **Les pixels** vont de 0 (sombre) à 1 (clair), comme `sb.datasets.digits()`.

::: tip Tu viens de PyTorch ou de Keras ?
`sb.pattern_finder(32, size=3)` est `Conv2d` / `Conv2D` (aussi `sb.Conv2d`, `sb.Conv2D`), avec `keep_size=True` pour `padding="same"` et `step` pour `stride`. `sb.shrink(2)` est `MaxPool2d(2)` / `MaxPooling2D(2)` (aussi `sb.MaxPool2d`). `sb.mess_with_it` ressemble à `RandomTranslation`, `RandomRotation`, `RandomZoom` et `RandomFlip` de Keras en une seule couche (aussi `sb.augment`). `sb.from_folder` est l'`ImageFolder` de torchvision, et `bro.what_it_sees` donne les *feature maps* (aussi `bro.feature_maps`). Une différence avec PyTorch : smolbrain met les cartes (les couleurs) **en dernier**, `(exemples, hauteur, largeur, cartes)`, comme Keras et comme les fichiers d'images. PyTorch les met en premier.
:::

## Sous le capot

- [`core/tensor.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/core/tensor.py) : `windows()`, la seule nouvelle opération. Sa règle de blâme est la partie intéressante : un pixel est dans jusqu'à 9 carrés de 3 x 3 à la fois, donc il reçoit le blâme de chacun, additionné.
- [`layers/conv.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/conv.py) : le chercheur de motifs, en une vingtaine de lignes de réflexion. Il met chaque carré de chaque image sur sa propre ligne, les motifs côte à côte en colonnes, et fait un seul `@` : chaque motif, à chaque endroit, dans chaque image, en une seule multiplication. C'est aussi comme ça que font les vraies bibliothèques (le nom sérieux est *im2col*).
- [`layers/pooling.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/pooling.py) : `shrink`, c'est `windows(2, step=2)`, puis `max`. Rien d'autre.
- [`layers/augment.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/augment.py) : pour tourner une image, on ne déplace pas les anciens pixels. Pour chaque pixel de la *nouvelle* image, on calcule d'où il vient dans l'ancienne (on défait le déplacement, la rotation, le zoom), et on copie le pixel le plus proche. Comme ça, aucun pixel de la nouvelle image ne reste vide.
- [`data/images.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/images.py) : un lecteur de PNG en 150 lignes environ. Un fichier PNG est une liste de morceaux ; les pixels sont compressés avec zlib (fourni avec Python), après que chaque ligne a été écrite comme une différence avec ses voisins. Lire, c'est défaire les deux. Il a été vérifié face à Pillow sur toutes les sortes de PNG.
- [`backend/numpy_backend.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/backend/numpy_backend.py) : trois nouvelles choses qu'un backend doit savoir faire : `windows`, `add_windows` (son contraire, pour le blâme) et `pick_pixels` (pour `mess_with_it`).

## À toi

**1.** Dans le `show_me_inside` plus haut, vérifie à la main les 1 168 nombres de la couche 3 et les 25 664 nombres de la couche 6. Puis : si les chiffres faisaient 280 x 280 au lieu de 28 x 28, lequel des deux nombres changerait ?

::: details Réponse
La couche 3 a 16 motifs. Chacun regarde des carrés de 3 x 3 sur les 8 cartes qui arrivent : 3 x 3 x 8 = 72 nombres, plus un biais, donc 73. Et 16 x 73 = **1 168**. La couche 6, ce sont 64 neurones, chacun relié aux 400 nombres de `flatten` : 400 x 64 = 25 600, plus 64 biais, **25 664**.

Avec des images 10 fois plus grandes, la couche 3 ne changerait pas du tout : un motif fait 3 x 3, quelle que soit la taille de l'image, il glisse juste sur plus d'endroits. La couche 6 grossirait beaucoup, parce que `flatten` donnerait bien plus de nombres. C'est pour ça que les cerveaux qui voient rétrécissent leurs cartes plusieurs fois avant les neurones.
:::

**2.** Écris le motif qui trouve les traits **couchés**, et essaie-le sur `standing` et sur `lying`.

::: details Réponse
Retourne le motif debout : les lignes deviennent des colonnes.

```python
lying_pattern = pattern.T
print(lying_pattern)
for image in (standing, lying):
    print((image.reshape(1, 5, 5, 1).windows(3).reshape(3, 3, 3, 3) * lying_pattern).sum(axis=(2, 3)))
```

```
numbers([[-1., -1., -1.],
         [ 2.,  2.,  2.],
         [-1., -1., -1.]])
numbers([[0., 0., 0.],
         [0., 0., 0.],
         [0., 0., 0.]])
numbers([[-3., -3., -3.],
         [ 6.,  6.,  6.],
         [-3., -3., -3.]])
```

Rien sur le trait debout, et une ligne de 6 juste là où est le trait couché. Deux motifs, deux cartes : c'est un chercheur de motifs à 2 motifs.
:::

**3.** Entraîne de nouveau le cerveau endurci, avec `sb.mess_with_it(flip=True)`. Est-il meilleur ou moins bon sur `later` ? Demande pourquoi à `where_it_fails`.

::: details Réponse
```python
sb.same_luck(0)
flippy = sb.Brain("flipped digits")
flippy.thinks_with(
    sb.mess_with_it(flip=True),
    sb.pattern_finder(8),
    sb.shrink(2),
    sb.pattern_finder(16),
    sb.shrink(2),
    sb.flatten(),
    64,
)
flippy.here_is_stuff(learning)
flippy.be_wrong_less(times=3, quiet=True)
flippy.prove_it(later)
flippy.where_it_fails(later)
```

```
right 11,555 times out of 12,000: 96.3%
(always answering 1 would be right 11.1% of the time)
           guessed
              0     1     2     3     4     5     6     7     8     9
it was  0   1204     3     .     .     1     1     3     .     1     4
        1      .  1320     5     2     3     .     .     4     .     .
        2      1     5  1069    13     1     6    21     2     3     2
        3      .     4     3  1192     .    14     .     2     4     .
        4      1     5     1     .  1125     .     2     6     2     6
        5      1     .    25    21     .  1059     7    21     2     .
        6      2     4    22     .     4     .  1146     .     3     1
        7      4     9     7     5     8     .     2  1190     1     4
        8      6     6     3    18     7     3     9     1  1131     9
        9      7     5     1    31    15     7     .    25     8  1119

most confused:
  9 taken for 3: 31 times
  5 taken for 2: 25 times
  9 taken for 7: 25 times
```

Moins bon : 96,3 % au lieu de 97,5 %. La moitié des 5 dont il a appris étaient retournés, et un 5 retourné de gauche à droite ressemble beaucoup à un 2 : il prend maintenant des 5 pour des 2. Pareil pour les 3 et les 9, dont les formes retournées n'existent pas dans de vrais chiffres. Chambouler les images n'aide que si l'image chamboulée garde sa réponse. Pour des chiffres, pas de retournement. Pour des chats, des chiens ou des vêtements, vas-y.
:::

## Récap

- Un cerveau à plat voit une liste de pixels. Déplace le chiffre, et il est perdu.
- `sb.pattern_finder(32, size=3)` fait glisser 32 petits motifs sur l'image, et donne une carte de l'endroit où est chacun. Les mêmes quelques nombres servent partout : peu de nombres à apprendre, et un motif trouvé ici est trouvé là aussi.
- `sb.shrink(2)` garde le plus grand nombre de chaque carré de 2 x 2 : des cartes plus petites, moins pointilleuses sur les endroits.
- Des chercheurs de motifs puis des shrinks, quelques fois, puis `flatten` et des neurones : un cerveau qui voit. Son nom sérieux est un **réseau convolutif** (CNN).
- `bro.what_it_sees(image)` dessine les cartes.
- `sb.mess_with_it()`, en premier dans le cerveau, déplace, tourne et zoome les images pendant qu'il apprend : il s'habitue aux images en désordre. `.on(data)` fait une copie en désordre, pour tester.
- `sb.from_folder("pets")` charge des images depuis des dossiers, un par réponse. `sb.to_folder(data, "pets")` les écrit.

**La suite :** au chapitre 9, on regarde ce que **coûte** un cerveau. Combien de mémoire, combien de temps, et comment faire plus avec moins : un budget de mémoire, des nombres qui prennent 2 octets au lieu de 4, ou même 1.
