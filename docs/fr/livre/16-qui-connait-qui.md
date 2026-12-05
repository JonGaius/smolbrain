# 16. Qui connaît qui

*Un chapitre bonus : d'autres sortes de cerveaux.*

**Noms sérieux :** **réseau de neurones sur graphe (GNN)**, **réseau convolutif sur graphe (GCN)**, classification de nœuds.

Jusqu'ici, chaque exemple était seul. Un chiffre est un chiffre, quel que soit le chiffre d'à côté dans les données. Une fleur ne connaît pas les autres fleurs.

Mais beaucoup de données parlent de liens : des gens et qui est ami avec qui, des pages web et les pages vers lesquelles elles pointent, des atomes et leurs liaisons, des routes et des carrefours. Là, un exemple seul dit peu de choses, et ses voisins en disent beaucoup. On devine beaucoup de choses sur quelqu'un à partir de ses amis.

Dans ce chapitre, un cerveau apprend à partir d'un **graphe** : des points, et des liens entre eux. Il devine le club de chaque élève d'une école, et il fait bien mieux dès qu'on le laisse demander aux voisins.

**Tu vas apprendre :**

- ce qu'est un graphe, comme données : des points avec des nombres, et des liens ;
- comment un cerveau apprend à partir de quelques points, et devine tous les autres ;
- comment marche **demander aux voisins**, et pourquoi deux couches entendent les amis des amis ;
- quand les liens aident, et quand ils n'aident pas.

## Une école

```python
import smolbrain as sb

school = sb.datasets.school()
print(school)
print(school.graph)
print(school.columns)
```

```
GraphData("school": 400 of the 400 points of a graph with 1,167 links, answers one of: chess, drama, football, robots)
graph(400 points, 1,167 links)
['puzzles', 'maths', 'quiet', 'singing', 'costumes', 'stories', 'running', 'outdoors', 'teams', 'coding', 'building', 'science']
```

400 élèves, quatre clubs : échecs (*chess*), théâtre (*drama*), foot (*football*) et robots. Chaque élève a répondu oui ou non à 12 choses qu'il pourrait aimer, et 1 167 paires d'élèves sont amis. L'école est inventée par smolbrain, la même à chaque fois, comme `who_did_it` au chapitre 10. Inventée, parce qu'on veut savoir exactement ce qu'il y a dedans : les goûts d'un élève donnent un indice sur son club, mais seulement un petit ; les amis sont surtout du même club, mais pas toujours.

En français, c'est `sb.datasets.ecole()`.

Voici l'élève 0 :

```python
pupil = school.example(0).tolist()
print([thing for thing, yes in zip(school.columns, pupil) if yes])
print(school.right_answers()[0])
friends = school.graph.neighbors(0)
print(friends)
print([school.right_answers()[f] for f in friends])
```

```
['puzzles', 'quiet', 'singing', 'teams', 'building', 'science']
robots
[29, 105, 170, 288]
['robots', 'robots', 'robots', 'robots']
```

L'élève 0 aime six choses, des quatre clubs : les puzzles et le calme (échecs), chanter (théâtre), les équipes (foot), construire et les sciences (robots). Difficile à dire. Mais ses quatre amis sont tous au club robots, et lui aussi.

En tableau, l'école ressemble à n'importe quelles données :

```python
sb.peek(school, 3)
```

```
school: 400 examples of 12 columns, answers one of: chess, drama, football, robots

  puzzles  maths  quiet  singing  costumes  stories  running  outdoors  teams  coding  building  science  ->  answer
        1      0      1        1         0        0        0         0      1       0         1        1  ->  robots
        0      1      0        1         0        0        1         0      0       0         1        1  ->  robots
        0      0      0        1         1        0        0         0      0       1         1        0  ->  drama
```

Les liens, c'est ce que le tableau ne montre pas.

## En connaître quelques-uns, deviner les autres

Dans la vraie vie, on connaît le club de quelques élèves, et on veut deviner celui des autres. Disons qu'on en connaît 80, un cinquième de l'école :

```python
sb.same_luck(0)
known, unknown = sb.split(school, keep_for_later=0.8)
print(len(known), len(unknown))
```

```
80 320
```

Couper un graphe ne le coupe pas en deux : les deux parties sont les mêmes 400 élèves et les mêmes amitiés. `split` ne fait que cacher des réponses. `known` contient les 80 élèves dont on connaît le club, `unknown` les 320 autres, et chaque élève voit toujours tous ses amis, connus ou pas.

D'abord, un cerveau qui regarde chaque élève seul, avec les couches qu'on connaît :

```python
sb.same_luck(0)
alone = sb.Brain("alone")
alone.thinks_with(16, 16)
alone.be_wrong_less(known, times=100, quiet=True)
alone.prove_it(unknown)
```

```
MemorizedItWarning: 98.8% right on what it learned from, 34.4% on new examples: it memorized instead of learning.
  try: more examples first. then forget_on_purpose(0.2), or a smaller brain
right 110 times out of 320: 34.4%
(always answering drama would be right 26.6% of the time)
```

À peine mieux que de toujours répondre le plus gros club. Il a appris les 80 élèves par cœur, et smolbrain le dit : avec 12 réponses oui/non qui ne font que suggérer le club, 80 exemples ne suffisent pas. Et plus d'exemples n'y changeraient rien : les goûts n'en disent pas assez.

## Demander aux voisins

```python
sb.same_luck(0)
friendly = sb.Brain("friendly")
friendly.thinks_with(sb.ask_the_neighbors(16), 16)
friendly.be_wrong_less(known, times=100, quiet=True)
friendly.prove_it(unknown)
```

```
MemorizedItWarning: 97.5% right on what it learned from, 70.3% on new examples: it memorized instead of learning.
  try: more examples first. then forget_on_purpose(0.2), or a smaller brain
right 225 times out of 320: 70.3%
(always answering drama would be right 26.6% of the time)
```

Une seule couche a changé, et 34,4 % est devenu 70,3 %.

`sb.ask_the_neighbors(16)` (en français `sb.demander_aux_voisins(16)`) fait deux choses, pour tous les élèves à la fois :

1. **la moyenne** : chaque élève prend la moyenne de ses propres nombres et de ceux de ses amis. L'élève 0 et ses 4 amis : chacun compte pour un cinquième ;
2. **réfléchir** : 16 neurones regardent cette moyenne, comme au chapitre 2.

Après la moyenne, l'élève 0 n'est plus « aime les puzzles, chanter, les équipes... », mais « mon groupe aime beaucoup construire, coder et les sciences ». Chaque élève seul, c'est du bruit ; cinq élèves du même club, en moyenne, ressemblent beaucoup plus à leur club. Le bruit s'annule, ce qu'ils ont en commun s'additionne.

Et les élèves inconnus aident aussi. Quand smolbrain réfléchit à un graphe, il réfléchit aux 400 points ensemble, puis garde les lignes qu'on lui a demandées. La moyenne d'un élève connu inclut les goûts de ses amis inconnus : personne n'a besoin de connaître leur club pour que leurs goûts comptent.

## Les amis des amis

Une couche de questions, et chaque élève entend ses amis. Deux couches, et il entend les amis de ses amis, parce que dans la deuxième couche, chaque ami apporte une moyenne qui inclut déjà *ses* amis :

```python
sb.same_luck(0)
social = sb.Brain("social")
social.thinks_with(sb.ask_the_neighbors(16), sb.ask_the_neighbors(16))
social.be_wrong_less(known, times=100)
social.prove_it(unknown)
social.show_me_inside()
```

```
brain "social" looks at 12 columns and answers one of: chess, drama, football, robots (from the school data)
round   1/100  wrong by 1.4140
round  10/100  wrong by 1.1558
round  20/100  wrong by 0.8169
round  30/100  wrong by 0.4190
round  40/100  wrong by 0.1725
round  50/100  wrong by 0.0754
round  60/100  wrong by 0.0378
round  70/100  wrong by 0.0223
round  80/100  wrong by 0.0151
round  90/100  wrong by 0.0112
round 100/100  wrong by 0.0088
right 288 times out of 320: 90.0%
(always answering drama would be right 26.6% of the time)
brain "social": looks at 12 columns, answers one of: chess, drama, football, robots

     layer                                         gives  numbers
  1  ask_the_neighbors(16, then=ignore_negatives)  16         208
  2  ask_the_neighbors(16, then=ignore_negatives)  16         272
  3  neurons(4, inputs=16, then=None)              4           68

  548 numbers to learn, 2.1 KB
  judged by surprise, learns like smart_steps
```

**90,0 %**, avec 80 clubs connus, et 548 nombres. Plus d'avertissement sur le par cœur : les nouveaux élèves sont devinés presque aussi bien que les connus.

Les nombres du tableau sont ceux de neurones ordinaires : 12 entrées × 16 + 16 biais = 208. Demander aux voisins n'apprend rien tout seul : la moyenne n'a pas de nombres à apprendre, elle est décidée par les liens. Tout ce que le cerveau apprend est dans les neurones.

```python
print(social.guess(unknown.pick(range(5))), unknown.pick(range(5)).right_answers())
```

```
['drama', 'drama', 'chess', 'football', 'drama'] ['drama', 'drama', 'chess', 'football', 'chess']
```

Quatre sur cinq, comme on peut l'attendre de 90 %.

Ce genre de cerveau est un **réseau de neurones sur graphe** (*graph neural network*, GNN). C'est comme ça que les boutiques en ligne devinent ce que tu vas aimer à partir de ce qu'ont acheté les gens qui te ressemblent, que les banques repèrent des réseaux de faux comptes qui se paient entre eux, et que les chimistes devinent ce que fait une molécule à partir de ses atomes et de leurs liaisons.

## Comment ça marche

Les liens deviennent un tableau, `school.graph.mix`, avec une ligne et une colonne par élève (400 x 400). La ligne `i` dit combien l'élève `i` écoute chaque élève : la même part pour lui-même et chacun de ses amis, 0 pour tous les autres. L'élève 0 a 4 amis, donc sa ligne contient cinq fois 0,2, et 395 zéros.

Alors faire la moyenne de chaque élève avec ses amis, tous à la fois, c'est une seule multiplication : `mix @ x`. Le `@` du chapitre 1, encore. Et le blâme repasse à travers, comme à travers n'importe quel `@` : les nombres d'un élève sont blâmés pour les erreurs des réponses de ses amis, selon la part qu'ils y avaient.

Un tableau de 400 x 400 nombres, ça va. Pour un million de points, ce serait mille milliards de nombres, presque tous à zéro : les grosses bibliothèques ne gardent que les liens. smolbrain garde tout le tableau, pour rester simple.

::: tip Tu viens de PyTorch, Keras ou Hugging Face ?
`sb.from_graph(points, links, answers)` (en français `sb.depuis_un_graphe(points, liens, reponses)`) c'est le `Data(x=..., edge_index=..., y=...)` de PyTorch Geometric avec un `train_mask` : ici, les points qui ont une réponse sont les exemples, et `split` fait les masques. `ask_the_neighbors(16)` est une convolution de graphe par moyenne avec une boucle sur soi-même (proche de `GraphConv`/`GCNConv`, aussi `sb.GCNConv`), suivie de `Linear` et `ReLU` : `GCNConv` utilise `D^-1/2 (A+I) D^-1/2` au lieu de notre `D^-1 (A+I)`. L'apprentissage se fait sur tout le graphe : le graphe entier en une bouchée.
:::

## Sous le capot

- [`data/graph.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/graph.py) : `from_graph`, le `Graph` (ses points, ses liens dans les deux sens, son tableau `mix`), et `Points` : les nombres de certains points, qui se souviennent du graphe auquel ils appartiennent. `GraphData` est un jeu de données dont `pick`, et donc `split`, gardent tout le graphe.
- [`brain/brain.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/brain/brain.py) : quand `think` reçoit des `Points`, il fait passer tous les points du graphe dans les couches, à l'intérieur de `linked(graph.mix)`, puis garde les lignes demandées. Un graphe s'apprend entier : le cerveau ne le coupe pas en bouchées.
- [`layers/graph.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/graph.py) : `ask_the_neighbors`, c'est `neurons(mix @ x)`. En dehors d'un graphe, il le dit.
- [`data/datasets/__init__.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/datasets/__init__.py) : `school()`. Un élève aime chacune des 3 choses de son club avec une chance de 55 %, les autres 35 %. Chaque élève se fait 3 amis, dans son propre club 80 % du temps.

## À toi

**1.** Les liens aident parce que les amis sont surtout du même club. Et s'ils ne l'étaient pas ? `sb.datasets.school(same_club=...)` (en français `meme_club=`) choisit à quelle fréquence un élève choisit un ami dans son propre club. Essaie 0.8, 0.5 et 0.25, avec le cerveau `social`.

::: details Réponse
```python
for same in [0.8, 0.5, 0.25]:
    other = sb.datasets.school(same_club=same)
    sb.same_luck(0)
    k, u = sb.split(other, keep_for_later=0.8)
    sb.same_luck(0)
    b = sb.Brain("social")
    b.thinks_with(sb.ask_the_neighbors(16), sb.ask_the_neighbors(16))
    b.be_wrong_less(k, times=100, quiet=True)
    print(same, b.prove_it(u, quiet=True).score)
```

```
0.8 0.9
0.5 0.675
0.25 0.409375
```

(avec deux `MemorizedItWarning`, pour 0.5 et 0.25.) À 0.25, un quart des amis sont du même club : avec quatre clubs, c'est ce que donnent des amis choisis au hasard. Les liens ne disent rien, et le cerveau retombe près des 34,4 % du cerveau seul. Un réseau sur graphe ne vaut que ce que valent ses liens : il parie que des points liés se ressemblent. Quand c'est vrai, il gagne gros. Quand ce n'est pas vrai, il n'a rien à gagner.
:::

**2.** Deux couches de questions entendent les amis des amis. Est-ce que plus de couches continuent d'aider ? Essaie 1, 2, 3, 4 et 6 couches de `ask_the_neighbors(16)`.

::: details Réponse
```python
for n in [1, 2, 3, 4, 6]:
    sb.same_luck(0)
    b = sb.Brain("deep")
    b.thinks_with(*[sb.ask_the_neighbors(16) for _ in range(n)])
    b.be_wrong_less(known, times=100, quiet=True)
    print(n, b.prove_it(unknown, quiet=True).score)
```

```
1 0.7125
2 0.9
3 0.95625
4 0.965625
6 0.965625
```

(avec un `MemorizedItWarning` pour 1 couche.) 3 couches atteignent 95,6 %, 4 atteignent 96,6 %, puis ça s'arrête. Chaque couche élargit le cercle que chaque élève entend, mais dans une école de 400 où chacun a à peu près 6 amis, 3 ou 4 pas atteignent déjà presque tout son club. Au-delà, le cercle contient tout le monde, et les moyennes de tous les élèves commencent à se ressembler : les gros réseaux sur graphe doivent y faire attention (ça s'appelle le *sur-lissage*, *over-smoothing*). Ici, ça n'a pas encore fait de mal.
:::

**3.** `ask_the_neighbors` a un tableau de 208 nombres pour 12 entrées et 16 neurones, exactement comme `sb.neurons(16)`. Alors qu'est-ce qui le rend différent, et pourquoi la moyenne n'a-t-elle pas besoin de nombres à elle ?

::: details Réponse
Les neurones sont les mêmes : 12 × 16 poids + 16 biais. La différence, c'est ce qu'ils regardent : la moyenne de l'élève et de ses amis, au lieu de l'élève seul. La moyenne est décidée par les liens (chacun compte pareil), donc il n'y a rien à apprendre. Des couches de graphe plus sophistiquées l'apprennent : l'*attention* sur les graphes (l'attention du chapitre 10, entre voisins seulement) permet à chaque élève d'apprendre quels amis écouter davantage.
:::

## Résumé

- Un graphe, c'est des points avec des nombres, et des liens. `sb.from_graph(points, links, answers)` en fait des données ; `None` pour les réponses qu'on ne connaît pas.
- Couper un graphe cache des réponses, ça ne coupe pas le graphe : chaque point voit toujours tous ses voisins.
- `sb.ask_the_neighbors(16)` : chaque point fait la moyenne de lui-même et de ses voisins, puis des neurones réfléchissent. Deux de ces couches, et les points entendent les amis des amis. Un **réseau de neurones sur graphe**.
- Dans notre école, les goûts seuls donnaient 34,4 % ; avec les amis, 70,3 % ; avec les amis des amis, 90,0 %. Les liens aident autant que les points liés se ressemblent.

**Ensuite :** le chapitre 17, le dernier, revient à l'invention. Les rêves du chapitre 15 étaient flous. Deux autres façons d'inventer sont derrière la plupart des images générées d'aujourd'hui : un faussaire contre un détective, et un cerveau qui apprend à nettoyer du bruit, un peu à la fois.
