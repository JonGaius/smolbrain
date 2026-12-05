# 6. A-t-il vraiment appris ?

**Noms sérieux :** évaluation, précision (accuracy), matrice de confusion, surapprentissage (overfitting).

À la fin du chapitre 5, le cerveau des chiffres trouvait 95,4 % des chiffres qu'il n'avait jamais vus. C'est un seul nombre. Il ne dit pas quels chiffres il rate, à quel point il était sûr, ce qu'il regarde, ni s'il ferait mieux avec plus de tours ou moins.

Un cerveau, c'est un tas de nombres que personne n'a écrits à la main. On ne peut pas les lire. Mais on peut l'**interroger**, comme un prof qui vérifie le travail d'un élève. Ce chapitre parle de ces questions.

**Tu vas apprendre :**

- comment donner à un cerveau une note qui veut dire quelque chose, avec `prove_it` (« prouve-le ») ;
- à quel point il est sûr de chaque réponse, avec `how_sure` ;
- ce qu'il confond, et ses pires erreurs ;
- ce qu'il regarde, dans une image ;
- comment voir un cerveau **apprendre par cœur** au lieu d'apprendre, et quoi faire ;
- comment lui demander pourquoi il a fait les choix qu'il a faits tout seul.

On part du cerveau des chiffres du chapitre 5 :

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

## Prouve-le

```python
bro.prove_it(plus_tard)
```

```
right 11,448 times out of 12,000: 95.4%
(always answering 1 would be right 11.1% of the time)
```

La première ligne, c'est la note : la part de bonnes réponses (« juste 11 448 fois sur 12 000 »). Son nom sérieux est l'**accuracy** (la justesse).

La deuxième ligne est là pour garder la note honnête. C'est ce qu'obtiendrait un **cerveau flemmard** : un cerveau qui n'a rien appris, et qui donne toujours la réponse la plus fréquente. Ici, 1 est le chiffre le plus fréquent, et répondre toujours 1 serait juste 11,1 % du temps. Notre cerveau fait bien mieux.

Pourquoi s'embêter ? Parce qu'une note toute seule peut tromper. Imagine un cerveau qui repère une maladie rare, présente chez 1 personne sur 100. Un cerveau qui dit toujours « en bonne santé » a raison 99 % du temps, et ne sert absolument à rien. Si ton cerveau ne bat pas largement le cerveau flemmard, il n'a pas appris grand-chose.

`prove_it` renvoie aussi ce qu'il a trouvé, pour t'en servir dans ton code :

```python
preuve = bro.prove_it(plus_tard, quiet=True)
preuve.score     # 0.954
preuve.right     # 11448
```

Pour un cerveau qui répond des nombres, `prove_it` dit de combien il se trompe en moyenne, et compare avec un cerveau qui répond toujours la moyenne. Le voici sur le cerveau des maisons du chapitre 5, celui avec `make_it_fair`, appelé `prix` ici, et ses quartiers gardés pour plus tard, `plus_tard_maisons` :

```python
prix.prove_it(plus_tard_maisons)
```

```
off by 0.3749 on average, on 4,128 examples
(always answering the average, 2.076, would be off by 0.9269)
```

Les prix sont en centaines de milliers de dollars : le cerveau se trompe d'environ 37 000 $ en moyenne. Un cerveau qui devinerait toujours le prix moyen se tromperait de 93 000 $.

## À quel point il est sûr ?

`guess` donne une réponse. `how_sure` (« à quel point sûr ») donne **toutes** les réponses, avec à quel point le cerveau est sûr de chacune :

```python
bro.how_sure(plus_tard.example(0))
```

```
100.0% 1, and 9 others below 0.1%
```

`plus_tard.example(0)`, c'est le premier exemple gardé pour plus tard. Celui-là est un 1 facile. En voici un plus dur, l'exemple 10 :

```python
bro.how_sure(plus_tard.example(10))
```

```
74.2% 6, 16.2% 5, 8.5% 8, 0.8% 0, 0.1% 1, 0.1% 2, and 4 others below 0.1%
```

Le cerveau dit 6, et il a raison. Mais il n'est sûr qu'à 74 % : il hésite avec un 5 et un 8. C'est bon à savoir. Un cerveau sûr à 74 % pourrait demander à un humain de vérifier. Un cerveau sûr à 100 %... peut quand même se tromper, on va le voir.

Ce sont les parts du chapitre 2 : `into_percentages` transforme les scores de la dernière couche en parts qui font 100 % au total (son nom sérieux : *softmax*).

## Là où il se trompe

```python
bro.where_it_fails(plus_tard)
```

```
           guessed
              0     1     2     3     4     5     6     7     8     9
it was  0   1188     .     .     .     1     1     2     .    10    15
        1      .  1323     5     .     2     .     .     2     2     .
        2      8     5  1066     2     4     1     6    11    18     2
        3      3     7    22  1134     3     6     1    12    26     5
        4      2     6     6     .  1085     1     4    10     2    32
        5      8     4     1    35     .  1052     8     5    10    13
        6     11     3     2     .     2     6  1153     .     4     1
        7      2     5    11     1     2     .     .  1186     1    22
        8      4    12     5    15     4    13     5     3  1094    38
        9      2     3     1    12    12     2     .    13     6  1167

most confused:
  8 taken for 9: 38 times
  5 taken for 3: 35 times
  4 taken for 9: 32 times
```

Lis-le ligne par ligne. La ligne « it was 4 » (« c'était un 4 ») dit : sur tous les vrais 4, le cerveau a dit « 4 » 1 085 fois, « 9 » 32 fois, « 7 » 10 fois... Les grands nombres sur la diagonale sont les bonnes réponses. Tout le reste, ce sont des erreurs, et `.` veut dire zéro.

Les erreurs ont du sens : un 8 et un 9 ont tous les deux une boucle en haut. Un 4 fermé en haut ressemble à un 9. Son nom sérieux est la **matrice de confusion** : un tableau de ce qui est confondu avec quoi.

Ce tableau te dit quoi réparer. Si le cerveau mélange les 4 et les 9, donne-lui plus de 4 et de 9, ou un cerveau qui voit mieux les formes (chapitre 8).

## Les pires devinettes

Le tableau compte les erreurs. `worst_guesses` (« les pires devinettes ») les montre : les mauvaises réponses dont le cerveau était le **plus sûr**.

```python
pires = bro.worst_guesses(plus_tard, 3)
```

```
     -----:  :--=@@@=                                                   ...=*@@@@@@@=
    -@@@@@@@@@@@@@@@%                      -@.   #-                 -%@@@@@@@@@@%==:
     .==*@@@@@%#@@%:                      -@%.  =@-                *@@%@@@@@@@@@@@@@+
               +@@@@%                    +%+   .%%                 @@@@@@@%=.     -@@*
                .+%@%                  :%@@@@@#@@%####@@%          :###=:          %@@
                :@@@%                #@@%+:...-@-     ...         *@=             =@@%
              .#@@@%:                @@.      ##                  @@@#-.       -%@@@+
            :+@@@@*                          .@.                   *@@@@@@@@@@@@@%=
          *@@@@@*.                                                     .=+++++=.
         .@@@@*
          +@-.
       said 7, was 3                  said 2, was 4                  said 0, was 5
         100% sure                      100% sure                      100% sure
```

Regarde-les, et sois honnête : tu aurais fait mieux ? Le « 3 » ressemble beaucoup à un 7. Le « 5 » ressemble à un 0. Certaines erreurs sont la faute du cerveau. D'autres sont celle des données : quelqu'un a écrit un chiffre bizarre, ou la bonne réponse elle-même est fausse. Regarder les pires devinettes, c'est comme ça qu'on le découvre.

Et remarque le « 100% sure ». Un cerveau peut être complètement sûr, et complètement faux. Être sûr, ce n'est pas avoir raison.

`worst_guesses` renvoie un dataset, pour regarder de plus près : `sb.peek(pires)`, ou `bro.how_sure(pires)`.

## Ce qu'il regarde

Quelle partie de l'image a fait dire au cerveau ce qu'il a dit ? `what_it_looks_at` (« ce qu'il regarde ») utilise l'astuce du chapitre 1 : on demande la réponse, puis on cherche qui blâmer. Cette fois, le blâme remonte jusqu'aux **pixels**.

```python
bro.what_it_looks_at(plus_tard.example(10))
```

```
the brain answers 6. what mattered most for that answer:

             *@@@@*:                         .--:=.
           .#@@@#::*+                        %%:
          .%@@%.                            =-
         .%@@#.                            @%
        .@@@-                            :+-
        .@@*:                          .=-:
        .@@@@@@*:                      .+==. .
         -@@#-*#%%%.                    ..-:  :=:=
           -@@@+::@@-                      .:- . #-
             :*@@#@@*                         :=- +
        the example                   what mattered
```

À droite : l'encre qui a poussé le cerveau vers « 6 ». C'est surtout le long trait de gauche. La boucle du bas, la partie qui en fait un 6 pour *toi*, compte à peine. C'est pour ça qu'il hésitait avec un 5 : un 5 aussi a un trait à gauche.

C'est comme ça qu'on a découvert que certains cerveaux « reconnaissaient » les loups à la neige derrière eux, ou des maladies au logo de l'hôpital dans le coin de la radio. Un cerveau apprend tout ce qui marche sur ses exemples, pas ce que tu voulais dire. `what_it_looks_at` te permet de vérifier. Son nom sérieux est une **carte de saillance** (*saliency map*).

## Apprendre par cœur

Au chapitre 5, on a gardé des exemples pour plus tard parce qu'un cerveau peut apprendre ses exemples **par cœur**. Regardons-le faire. Voici le même cerveau, avec seulement 300 exemples, et 60 tours :

```python
sb.same_luck(0)
quelques = apprentissage.pick(range(300))

bachoteur = sb.Brain("crammer")
bachoteur.thinks_with(sb.flatten(), 128)
bachoteur.be_wrong_less(quelques, times=60, check_with=plus_tard)
```

`check_with=plus_tard` (« vérifie avec ») est nouveau. Le cerveau n'apprend **pas** de `plus_tard`. Mais après chaque tour, il mesure aussi à quel point il s'y trompe :

```
brain "crammer" looks at 28 x 28 images and answers one of 10 choices (from the digits data)
round  1/60  wrong by 2.3840 (2.0054 on the check data)
round  6/60  wrong by 0.4315 (0.6859 on the check data)
round 12/60  wrong by 0.1111 (0.5984 on the check data)
round 18/60  wrong by 0.0238 (0.6466 on the check data)
round 24/60  wrong by 0.0074 (0.7091 on the check data)
...
round 60/60  wrong by 0.0005 (0.7915 on the check data)
```

Sur ses 300 exemples, il fait de mieux en mieux, presque parfait. Sur les données de contrôle (*check data*), il s'améliore jusqu'au tour 12, puis fait **pire**. `show_progress` (« montre les progrès ») le dessine :

```python
bachoteur.show_progress()
```

```
wrong by
    2.38 |*
         |o
         | *
         |
         | o*
         |  o
         |   *ooo           oooooooooooooooooooooooooooooooooooooooooo
         |    ** ooooooooooo
         |      ****
0.000527 |          **************************************************
         +------------------------------------------------------------
          1                                                         60  round

* learning data   o check data
```

Les deux lignes se séparent. C'est le portrait d'un cerveau qui apprend par cœur. Jusqu'au tour 12, il a appris des choses vraies pour tous les chiffres. Après, il a appris des choses vraies seulement pour *ses* 300 chiffres : celui-ci a une tache ici, celui-là penche un peu. Ça ne sert à rien sur de nouveaux chiffres, et ça gêne même. Son nom sérieux est le **surapprentissage** (*overfitting*).

`prove_it` le remarque tout seul :

```python
bachoteur.prove_it(plus_tard)
```

```
right 10,001 times out of 12,000: 83.3%
(always answering 1 would be right 11.1% of the time)
MemorizedItWarning: 100.0% right on what it learned from, 83.3% on new examples: it memorized instead of learning.
  try: more examples first: for images, sb.mess_with_it() makes more. then forget_on_purpose(0.2), or a smaller brain
```

Quand tu prouves un cerveau sur de nouveaux exemples, il se vérifie aussi sur les exemples dont il a appris. S'il y est bien meilleur (10 points ou plus), il te prévient : « 100 % de juste sur ce dont il a appris, 83,3 % sur de nouveaux exemples : il a appris par cœur au lieu d'apprendre ».

::: tip `show_progress(picture=True)`
Le graphique au-dessus est fait de caractères, donc il marche partout. Pour un vrai graphique dans une fenêtre, installe matplotlib avec `pip install "smolbrain[plot]"`, puis `bro.show_progress(picture=True)`.
:::

## Quoi faire

On a essayé les remèdes habituels, sur les mêmes 300 exemples. Chaque ligne est mesurée sur les 12 000 chiffres gardés pour plus tard :

| Ce qu'on a essayé | Tours | Juste sur ce dont il a appris | Juste sur de nouveaux chiffres |
|---|---|---|---|
| 300 exemples | 60 | 100 % | 83,3 % |
| 300, et `bro.forget_on_purpose(0.2)` | 60 | 100 % | 84,0 % |
| 300, et `bro.stop_when_bored(3)` | 13 | 99,0 % | 82,4 % |
| **3 000 exemples** | 60 | 100 % | **93,5 %** |
| 48 000 exemples (chapitre 5) | 3 | | **95,4 %** |

Trois leçons, de la plus importante à la moins importante :

1. **Plus d'exemples bat toutes les astuces.** Dix fois plus d'exemples : de 83 % à 93,5 %. Un cerveau ne peut pas apprendre 3 000 chiffres par cœur aussi facilement que 300, alors il doit apprendre à quoi ressemblent vraiment les chiffres.
2. **`forget_on_purpose`** (chapitre 4) aide un peu ici. Oublier une partie de ses nombres à chaque pas empêche le cerveau de compter sur un seul pixel. Ça aide plus avec de gros cerveaux et de longs entraînements.
3. **`stop_when_bored`** surveille les données de contrôle quand il y en a, et s'arrête quand elles ne s'améliorent plus. Il n'a pas rendu le cerveau meilleur, mais il a eu le même résultat en 13 tours au lieu de 60. Moins de temps, même cerveau.

La règle générale : le cerveau doit être juste assez gros, s'entraîner juste assez longtemps, sur autant d'exemples que tu peux en trouver.

::: warning Les données de contrôle ne sont pas les données de test
Si tu utilises `plus_tard` pour choisir le nombre de tours, ou la taille du cerveau, tu as appris quelque chose sur `plus_tard`. Sa note n'est plus tout à fait honnête. Les pros gardent **trois** parts : une pour apprendre, une pour vérifier pendant qu'ils choisissent (`check_with`), et une qu'ils ne regardent qu'une fois, tout à la fin (comme `sb.datasets.digits(test_set=True)`).
:::

## Pourquoi ?

Le cerveau a pris des décisions tout seul : il a deviné ce qu'il regarde, choisi son juge, décidé d'apprendre par bouchées. `why` (« pourquoi ») liste chaque décision, et sa raison :

```python
bachoteur.why()
```

```
brain "crammer": what it decided, and why

- it looks at 28 x 28 images: the digits data says so.
- it answers one of 10 choices: the digits data says so.
- its last layer has 10 neurons without activation: that's what one of 10 choices needs.
- it's judged by surprise: the right judge for one of 10 choices.
- it learns like smart_steps: the default.
- it learns from all 300 examples at once: few enough.
- it trained 60 rounds: wrong by 2.3840 at first, 0.0005 at the end (0.7915 on the check data).
- on 12,000 examples, it was right 83.3% of the time.
```

Ligne par ligne : il regarde des images de 28 x 28 parce que les données le disent ; il répond un choix parmi 10, pareil ; sa dernière couche a 10 neurones sans activation, parce que c'est ce qu'il faut pour un choix parmi 10 ; il est jugé par `surprise`, le bon juge pour ça ; il apprend avec `smart_steps`, par défaut ; il apprend des 300 exemples d'un coup, parce qu'ils sont assez peu nombreux ; puis ce qu'a donné son entraînement, et sa dernière preuve.

smolbrain devine beaucoup de choses pour toi. Ce n'est honnête que s'il peut te dire ce qu'il a deviné. Quand quelque chose te surprend, commence par `bro.why()`.

::: tip Tu viens de PyTorch, Keras ou scikit-learn ?
`bro.prove_it(donnees)` est `model.evaluate` (aussi `bro.evaluate`), avec l'accuracy dans `preuve.score`. `bro.how_sure` est `predict_proba` (aussi `bro.predict_proba`), et `bro.guess` est `predict` (aussi `bro.predict`). `bro.where_it_fails` est une matrice de confusion (aussi `bro.confusion_matrix`), `bro.worst_guesses` est `bro.top_errors`, `bro.what_it_looks_at` est une carte de saillance (aussi `bro.saliency_map`), `bro.show_progress` est `bro.plot_history`, et `bro.why` est `bro.explain`. `check_with=`, c'est ce que Keras appelle `validation_data=`.
:::

## Sous le capot

Le code est dans [`src/smolbrain/observe/`](https://github.com/JonGaius/smolbrain/tree/main/src/smolbrain/observe) et [`brain/checking.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/checking.py) :

- [`metrics.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/observe/metrics.py) : `Proof` (la note et le cerveau flemmard), `HowSure`, et `Confusion`. Une matrice de confusion, c'est une liste de listes de zéros : pour chaque devinette, on ajoute 1 à la ligne de la bonne réponse et à la colonne de la devinette.
- [`saliency.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/observe/saliency.py) : `what_it_looks_at`. L'exemple est copié avec `blame_me=True`, donc après `find_who_to_blame()` les pixels ont du blâme eux aussi. Le blâme de chaque pixel, multiplié par le pixel, dit combien son encre a poussé vers la réponse. Puis le blâme des nombres du cerveau est effacé : regarder ne doit rien changer.
- [`plots.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/observe/plots.py) : le graphique en caractères, et celui de matplotlib, importé seulement quand on le demande. smolbrain marche sans matplotlib.
- [`explain.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/observe/explain.py) : le **journal** du cerveau. Chaque fois que le cerveau décide quelque chose, il y écrit une ligne. `why()` la relit.
- [`training/trainer.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/trainer.py) : `check_with`. Après chaque tour, les données de contrôle traversent le cerveau sous `no_blame()` : mesurées, jamais apprises.

## À toi

**1.** Entraîne le cerveau des chiffres de ce chapitre avec `check_with=plus_tard` et `times=10`. Regarde `bro.show_progress()`. Est-ce qu'il apprend par cœur ?

::: details Réponse
```python
sb.same_luck(0)
bro = sb.Brain("digits")
bro.thinks_with(sb.flatten(), 128)
bro.be_wrong_less(apprentissage, times=10, check_with=plus_tard)
bro.show_progress()
```

```
round  1/10  wrong by 0.2480 (0.1797 on the check data)
round  2/10  wrong by 0.1641 (0.1848 on the check data)
...
round 10/10  wrong by 0.0872 (0.2792 on the check data)
```

Oui, et tôt : dès le tour 2, la ligne d'apprentissage descend et la ligne de contrôle monte. Pourtant `bro.prove_it(plus_tard)` dit 95,5 %, aussi bien qu'après 3 tours, et ne prévient pas. Comment peut-il se tromper plus et avoir raison autant ?

Le juge, `surprise`, ne compte pas seulement les erreurs : il punit le cerveau d'être **sûr** d'une mauvaise réponse. Tour après tour, le cerveau devient de plus en plus sûr de lui. Ses bonnes réponses restent bonnes. Mais ses mauvaises réponses deviennent des mauvaises réponses « sûres à 100 % », et celles-là coûtent cher. La note ne bouge pas, mais on ne peut plus se fier à son assurance. C'est aussi apprendre par cœur, en plus discret, et seule la ligne de contrôle le montre.
:::

**2.** Sur les fleurs du chapitre 5, appelle `where_it_fails`. Quelles espèces sont confondues, et lesquelles jamais ?

::: details Réponse
```python
fleurs = sb.datasets.flowers()
sb.same_luck(0)
apprentissage, plus_tard = sb.split(fleurs, keep_for_later=0.2)
bro = sb.Brain("flowers")
bro.thinks_with(16)
bro.be_wrong_less(apprentissage, times=100, quiet=True)
bro.where_it_fails(plus_tard)
```

```
                 guessed
                 setosa versico virgini
it was   setosa        5       .       .
        versico        .      13       .
        virgini        .       .      12
```

Les 30 justes : des nombres seulement sur la diagonale, et pas de partie « most confused ». (Les noms longs sont coupés à 7 lettres, pour garder le tableau étroit.)

Entraîne-le moins de tours, et les erreurs apparaissent. Avec `times=20`, elles sont entre versicolor et virginica, deux espèces qui se ressemblent : 5 virginica prises pour des versicolor. Setosa, avec ses pétales bien plus petits, est facile. Avec `times=5`, le cerveau n'a pas assez appris pour savoir même ça.
:::

**3.** Retour au cerveau des chiffres de ce chapitre (3 tours, sans `check_with`). Utilise `what_it_looks_at` sur sa pire devinette. Est-ce que ça te dit pourquoi le cerveau s'est trompé ?

::: details Réponse
```python
pires = bro.worst_guesses(plus_tard, 3)
bro.what_it_looks_at(pires.example(0))
```

```
the brain answers 7. what mattered most for that answer:

     -----:  :--=@@@=               .:. ..       ::
    -@@@@@@@@@@@@@@@%              =*+**%++#++-:*%*-
     .==*@@@@@%#@@%:                 ..:+== -  .:=.
               +@@@@%
                .+%@%                            . .
                :@@@%                           ++::
              .#@@@%:                        .:...
            :+@@@@*                          :.:
          *@@@@@*.                          :  .
         .@@@@*                           -@
          +@-.                            ..:.
        the example                   what mattered
```

Le cerveau a dit 7 pour un 3. Ce qui l'a le plus poussé vers « 7 », c'est le trait du haut, long et droit comme le haut d'un 7, puis la queue qui descend vers la gauche, comme la jambe d'un 7. La partie ronde à droite, celle qui en fait un 3, a à peine compté. Ce n'est pas une preuve, mais c'est un bon indice : ce cerveau regarde les pixels un par un, pas les formes. Les cerveaux qui voient les formes arrivent au chapitre 8.
:::

## Récap

- `bro.prove_it(plus_tard)` : la note sur de nouveaux exemples, à côté de celle d'un cerveau flemmard. Bats largement le cerveau flemmard.
- `bro.how_sure(exemple)` : à quel point il est sûr de chaque réponse. Sûr ne veut pas dire juste.
- `bro.where_it_fails(plus_tard)` : le tableau de ce qui est confondu avec quoi. `bro.worst_guesses(plus_tard)` : les erreurs dont il était le plus sûr.
- `bro.what_it_looks_at(exemple)` : quelles parties de l'exemple ont compté pour sa réponse.
- `check_with=plus_tard` et `bro.show_progress()` : quand les deux lignes se séparent, il apprend par cœur. Le premier remède, c'est plus d'exemples.
- `bro.why()` : chaque décision que le cerveau a prise tout seul, et pourquoi.

**Ensuite :** au chapitre 7, on garde le cerveau. Un cerveau entraîné est enregistré dans un fichier `.smol`, rouvert demain, et partagé avec un ami.
