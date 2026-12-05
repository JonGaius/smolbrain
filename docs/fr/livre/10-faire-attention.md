# 10. Faire attention

**Noms sérieux :** plongements (embeddings), **réseau récurrent (RNN)**, **GRU**, **attention**, **transformer**.

Jusqu'ici, les cerveaux regardaient des choses où l'ordre compte peu : les 4 mesures d'une fleur, ou les pixels d'une image, tous là d'un coup. Les phrases, c'est autre chose. « The cat saw the dog » (le chat a vu le chien) et « the dog saw the cat » ont exactement les mêmes mots. Seul leur **ordre** dit qui a fait quoi.

Ce chapitre apprend à un cerveau à lire. D'abord de la façon la plus simple, mot après mot, comme toi. Puis comme le font tous les grands modèles de langage : chaque mot **fait attention** aux autres.

**Tu vas apprendre :**

- comment les mots deviennent des nombres qu'un cerveau peut lire ;
- pourquoi mélanger les mots fait perdre l'ordre, et le sens avec ;
- comment un cerveau peut lire mot après mot, et pourquoi sa mémoire s'efface ;
- comment l'**attention** laisse chaque mot regarder tous les autres, directement ;
- pourquoi il faut dire à l'attention où est chaque mot ;
- ce qu'est un **bloc transformer** : la brique de tous les grands modèles de langage.

## Qui l'a fait ?

smolbrain vient avec un petit dataset de phrases sur des animaux (en anglais, comme le reste de l'API). Dans chacune, un animal fait quelque chose à un autre. Le cerveau doit répondre : qui l'a fait ?

```python
import smolbrain as sb

stories = sb.datasets.who_did_it()
sb.peek(stories, 6)
sb.same_luck(0)
learning, later = sb.split(stories, keep_for_later=0.2)
```

```
who did it: 10,000 examples of sentences of 18 words, answers one of: bee, cat, cow, dog, fox, hen, owl, pig

  the shy bee found the dog                                        ->  bee
  the tired bee , who was very tired , was found by the happy cow  ->  cow
  the fox , who was very shy , helped the dog                      ->  fox
  the happy fox was seen by the bee                                ->  bee
  the tired cow was found by the young dog                         ->  dog
  the small cat was seen by the owl                                ->  owl
```

Regarde la deuxième et la quatrième. « The happy fox was seen by the bee » (le renard joyeux a été vu par l'abeille) : c'est l'abeille qui l'a fait, même si le renard vient en premier. Et certaines phrases prennent leur temps : « the tired bee, who was very tired, was found by... » (l'abeille fatiguée, qui était très fatiguée, a été trouvée par...). Les deux animaux sont dans chaque phrase. Les mots seuls ne disent pas qui l'a fait ; leur ordre, si.

smolbrain a fabriqué ces phrases lui-même : ce sont toujours les mêmes 10 000, quoi que dise `sb.same_luck`.

## Les mots deviennent des nombres

Un cerveau ne lit que des nombres. Donc chaque mot reçoit un nombre : sa place dans une liste de tous les mots des données, le **vocabulaire** :

```python
print(stories.vocabulary)
print(stories.example(1))
```

```
['', '?', ',', 'angry', 'bee', 'big', 'by', 'called', 'cat', 'chased', 'cow', 'dog', 'followed', 'found', 'fox', 'happy', 'heard', 'helped', 'hen', 'old', 'owl', 'pig', 'pushed', 'saw', 'seen', 'shy', 'small', 'the', 'tired', 'very', 'was', 'who', 'young']
numbers([27., 28.,  4.,  2., 31., 30., 29., 28.,  2., 30., 13.,  6., 27., 15., 10.,
          0.,  0.,  0.])
```

« the » est le mot 27, « tired » le 28, « bee » le 4... Tous les exemples doivent avoir la même taille, donc chaque phrase est complétée à la fin par le mot vide `""` (le numéro 0), jusqu'à 18 mots. Le mot 1, `"?"`, sert pour les mots que le vocabulaire ne connaît pas.

Pour tes propres phrases, `sb.from_sentences(phrases, réponses)` fait la même chose : il fait le vocabulaire, numérote les mots, et complète. Les mots sont ce qu'il y a entre les espaces, donc mets des espaces autour des virgules.

Mais ces nombres ne sont que des places dans une liste. Le mot 28 n'est pas « plus grand » que le mot 4 ; « tired » ne vaut pas 7 fois « bee ». Les donner tels quels à des neurones n'aurait pas de sens. Donc la première couche d'un cerveau qui lit est `sb.word_to_numbers(16)` : un tableau avec une ligne de 16 nombres par mot. Chaque numéro de mot choisit sa ligne. Les lignes partent au hasard, et apprennent comme n'importe quel poids : les mots utilisés de la même façon finissent avec des lignes proches. Son nom sérieux est un **embedding** (plongement).

Après elle, chaque phrase fait 18 mots de 16 nombres : un bloc de forme (18, 16).

## Écraser les mots

La chose la plus simple à faire avec 18 mots de 16 nombres : en faire la moyenne, une seule liste de 16 nombres, et la donner aux neurones. `sb.mash()` fait ça :

```python
sb.same_luck(0)
mashed = sb.Brain("mashed")
mashed.thinks_with(sb.word_to_numbers(16), sb.mash(), 32)
mashed.here_is_stuff(learning)
mashed.be_wrong_less(times=5)
mashed.prove_it(later)
```

```
brain "mashed" looks at sentences of 18 words and answers one of: bee, cat, cow, dog, fox, hen, owl, pig (from the who did it data)
round 1/5  wrong by 1.2683
round 2/5  wrong by 0.7840
round 3/5  wrong by 0.7631
round 4/5  wrong by 0.7493
round 5/5  wrong by 0.7371
right 1,003 times out of 2,000: 50.1%
(always answering dog would be right 13.8% of the time)
```

50,1 % : bien mieux que 13,8 %, donc il a appris quelque chose. Il a appris quels sont les deux animaux de la phrase. Mais entre les deux, il joue à pile ou face. Évidemment : une moyenne se fiche de l'ordre.

```python
mashed.guess(["the cat saw the dog", "the dog saw the cat"])
```

```
['cat', 'cat']
```

Mêmes mots, même moyenne, même réponse. Des mots écrasés, c'est un sac de mots : l'ordre a disparu.

## Lire dans l'ordre

Toi, tu lis un mot après l'autre, et tu te souviens de ce que tu as lu. `sb.remembers_order(32)` fait ça. Il garde une **mémoire** de 32 nombres. À chaque mot, il fait une nouvelle mémoire avec l'ancienne et le nouveau mot :

```
memory = squash_both_ways(word @ weights_in + memory @ weights_back + biases)
```

Les mêmes poids servent à chaque mot, donc ce qu'il apprend sur « cat » en deuxième place marche pour « cat » n'importe où. À la fin, la mémoire est un résumé de la phrase, **dans l'ordre** : « the cat saw the dog » et « the dog saw the cat » laissent des mémoires différentes.

D'abord la version simple, `kind="simple"` :

```python
sb.same_luck(0)
simple = sb.Brain("simple reader")
simple.thinks_with(sb.word_to_numbers(16), sb.remembers_order(32, kind="simple"), 32)
simple.here_is_stuff(learning)
simple.be_wrong_less(times=5, quiet=True)
simple.prove_it(later)
```

```
right 589 times out of 2,000: 29.4%
(always answering dog would be right 13.8% of the time)
```

Pire que d'écraser ! Voyons où il se trompe. La moitié des phrases ont du bavardage (« , who was very tired , ») ; l'autre moitié sont courtes :

```python
who = stories.vocabulary.index("who")
rows = later.inputs.tolist()
short = later.pick([i for i, row in enumerate(rows) if who not in row])
chatty = later.pick([i for i, row in enumerate(rows) if who in row])
simple.prove_it(short)
simple.prove_it(chatty)
```

```
right 226 times out of 995: 22.7%
(always answering dog would be right 14.7% of the time)
right 363 times out of 1,005: 36.1%
(always answering cow would be right 13.2% of the time)
```

Il se trompe aussi sur les courtes. Donc le problème n'est pas seulement de se souvenir d'une longue phrase : il n'a pas appris du tout. Maintenant, entraîne le même cerveau sur des phrases **sans** bavardage (`sb.datasets.who_did_it(chatter=False)`, découpées et entraînées de la même façon) :

```
right 1,923 times out of 2,000: 96.2%
(always answering pig would be right 13.2% of the time)
```

96,2 %. Donc il sait lire. Ce sont les longues phrases qui l'empêchent d'apprendre. Voilà pourquoi : le blâme. Pour apprendre que le premier animal compte, le blâme de la réponse doit remonter, mot par mot, jusqu'au début de la phrase. À chaque mot, il repasse par `squash_both_ways`, et rapetisse un peu. Après 15 mots, il ne reste presque rien : les premiers mots ne reçoivent aucun blâme, et n'apprennent jamais. Son nom sérieux est le problème du **gradient qui disparaît** (*vanishing gradient*), et c'est la faiblesse classique des lecteurs simples.

## Des portes

`sb.remembers_order(32)` sans `kind` est un **GRU**. Il ajoute deux **portes**, apprises elles aussi, qui décident pour chaque nombre de la mémoire :

- la **porte qui garde** : combien de l'ancienne mémoire garder telle quelle. Un nombre gardé n'est pas écrasé à nouveau, donc il ne s'efface pas, et son blâme non plus ;
- la **porte qui oublie** : combien de l'ancienne mémoire utiliser pour faire la nouvelle.

```python
sb.same_luck(0)
gru = sb.Brain("gru reader")
gru.thinks_with(sb.word_to_numbers(16), sb.remembers_order(32), 32)
gru.here_is_stuff(learning)
gru.be_wrong_less(times=5, quiet=True)
gru.prove_it(later)
gru.prove_it(chatty)
```

```
right 2,000 times out of 2,000: 100.0%
(always answering dog would be right 13.8% of the time)
right 1,005 times out of 1,005: 100.0%
(always answering cow would be right 13.2% of the time)
```

Toutes les phrases, justes, même les bavardes. Les portes lui permettent de porter « the bee » à travers « , who was very very tired , » sans l'abîmer.

Le prix, c'est le temps. 5 tours ont pris environ 45 secondes sur mon ordinateur, contre 10 pour le simple et 3 pour l'écrasement. Lire mot après mot est lent : 18 petites étapes, l'une après l'autre, pour chaque bouchée. Et chaque étape a besoin de la précédente, donc on ne peut pas les faire ensemble.

## L'attention

Les grands modèles de langage ne lisent pas mot après mot. Chaque mot regarde **tous** les mots, directement, d'un coup. C'est l'**attention**.

Pour chaque mot, `sb.pay_attention()` fait trois listes de nombres, avec trois tableaux de poids :

- une **question** (*query*) : ce que ce mot cherche ;
- une **étiquette** (*key*) : ce que ce mot peut dire aux autres ;
- un **contenu** (*value*) : ce qu'il donne à ceux qui le choisissent.

Chaque mot compare sa question avec l'étiquette de chaque mot (un `@`, comme toujours : un grand nombre veut dire « c'est ce que je cherche »). `into_percentages` transforme les scores en parts qui font 100 %. Et chaque mot reçoit les contenus de tous les mots, chacun pesé par sa part. Dans « the dog was seen by the cat », le mot « by » peut demander « qui vient après moi ? » et recevoir surtout « cat ».

Pas de mémoire qui s'efface : le premier mot est aussi proche que le dernier. Et pas d'étapes l'une après l'autre : ce sont quelques gros `@`, pour tous les mots de toutes les phrases d'un coup.

```python
sb.same_luck(0)
looker = sb.Brain("looker")
looker.thinks_with(sb.word_to_numbers(16), sb.pay_attention(), sb.mash(), 32)
looker.here_is_stuff(learning)
looker.be_wrong_less(times=5, quiet=True)
looker.prove_it(later)
```

```
right 977 times out of 2,000: 48.9%
(always answering dog would be right 13.8% of the time)
```

48,9 % : pas mieux que d'écraser. Que s'est-il passé ? Relis la description : chaque mot compare sa question avec chaque étiquette. Rien là-dedans ne dit **où** sont les mots. Pour l'attention, « the cat saw the dog » et « the dog saw the cat » sont les mêmes 5 mots qui se regardent. L'attention voit des mots, pas des places.

## Où est chaque mot

La solution : avant l'attention, ajouter à chaque mot une liste de nombres qui dit où il est. `sb.position_tag()` garde une ligne de 16 nombres par place (premier, deuxième, ... dix-huitième), apprise, et l'ajoute au mot qui est à cette place. « cat » en deuxième place et « cat » en cinquième place ont maintenant des nombres différents.

```python
sb.same_luck(0)
bro = sb.Brain("who did it")
bro.thinks_with(sb.word_to_numbers(16), sb.position_tag(), sb.pay_attention(), sb.mash(), 32)
bro.here_is_stuff(learning)
bro.be_wrong_less(times=5, quiet=True)
bro.prove_it(later)
```

```
right 2,000 times out of 2,000: 100.0%
(always answering dog would be right 13.8% of the time)
```

Tout juste, en 6 secondes environ pour 5 tours : 7 fois plus rapide que le GRU.

On peut regarder ce qu'il fait. `bro.who_looks_at_whom(phrase)` montre, pour chaque mot, combien il a regardé chaque mot :

```python
bro.who_looks_at_whom("the dog was seen by the cat")
```

```
layer 3, pay_attention(heads=1, size=16): "the dog was seen by the cat"
each row is a word, and how much it looked at each word (in %).

       the dog was seen  by the cat (empty)
the      .   .   .    .  14  15   .      65
dog      .   .   .    .  31   .   .      61
was     11   .   .    .   .  13   .      63
seen     .   .   .    .   .   .  99       .
by       .   .   .    .   .   . 100       .
the      5   .   .    .   8  12   .      68
cat      .   .   .    .   .   .  63      32
```

Lis les lignes de « seen » et de « by » : 99 % et 100 % sur « cat », l'animal qui l'a fait. Le cerveau a trouvé tout seul la règle de ces phrases : après « was ... by », l'animal qui suit est celui qui l'a fait. Personne ne le lui a dit.

La dernière colonne, ce sont les mots vides qui complètent la phrase, tous ensemble. Un mot qui n'a rien à chercher met son attention là, comme sur une place de parking. Les grands modèles de langage font pareil avec leur premier mot : ça s'appelle un *attention sink* (un puits d'attention).

La phrase entière peut entrer, pas seulement des numéros : `bro.guess("the dog was seen by the cat")` lit le texte avec le vocabulaire du cerveau, et répond `'cat'`.

## Le bloc transformer

L'attention déplace l'information entre les mots. Ensuite, chaque mot doit réfléchir à ce qu'il a reçu. Un **bloc transformer**, `sb.thinking_block()`, met les deux ensemble :

1. `keep_it_steady`, puis `pay_attention` : chaque mot prend ce dont il a besoin chez les autres.
2. `keep_it_steady`, puis des neurones sur chaque mot, seul : 4 fois plus de neurones que de nombres par mot, puis retour à la même taille.

Autour de chaque partie, un **raccourci** (`shortcut`) : ce qui entre est ajouté à ce qui sort. Donc chaque partie n'a qu'à apprendre un changement, et le blâme a un chemin court pour revenir aux premières couches. `keep_it_steady` donne aux nombres de chaque mot une moyenne de 0 et un écart de 1, pour qu'ils ne grossissent pas, ou ne rapetissent pas, de bloc en bloc.

Sa sortie a la même forme que son entrée, donc on peut empiler les blocs. GPT-2, le petit, en empile 12. Ici, 2, avec 2 têtes chacun (`heads=2` : 2 attentions côte à côte, chacune cherche quelque chose de différent, sur 8 des 16 nombres) :

```python
sb.same_luck(0)
deep = sb.Brain("transformer")
deep.thinks_with(
    sb.word_to_numbers(16),
    sb.position_tag(),
    sb.thinking_block(2),
    sb.thinking_block(2),
    sb.mash(),
)
deep.here_is_stuff(learning)
deep.be_wrong_less(times=5, quiet=True)
deep.prove_it(later)
deep.show_me_inside()
```

```
right 2,000 times out of 2,000: 100.0%
(always answering dog would be right 13.8% of the time)
brain "transformer": looks at sentences of 18 words, answers one of: bee, cat, cow, dog, fox, hen, owl, pig

     layer                             gives    numbers
  1  word_to_numbers(16, words=33)     18 x 16      528
  2  position_tag(places=18)           18 x 16      288
  3  thinking_block(heads=2, size=16)  18 x 16    3,232
  4  thinking_block(heads=2, size=16)  18 x 16    3,232
  5  mash()                            16             0
  6  neurons(8, inputs=16, then=None)  8            136

  7,416 numbers to learn, 29.0 KB
  judged by surprise, learns like smart_steps
```

C'est ça, un transformer : les mots en nombres, les places ajoutées, des blocs empilés, et quelque chose à la fin qui donne la réponse. Un modèle de langage, c'est la même chose, en beaucoup plus gros, avec une différence à la fin : au lieu de « quel animal », il répond « quel mot vient ensuite ». C'est le chapitre 11.

Pour cette petite tâche, une seule attention suffisait. Les blocs commencent à compter quand les phrases deviennent plus difficiles, et les cerveaux plus gros.

Voici tous les cerveaux du chapitre :

| cerveau | juste sur `later` | 5 tours |
|---|---|---|
| écraser les mots | 50,1 % | environ 3 s |
| lire dans l'ordre, simple | 29,4 % | environ 10 s |
| lire dans l'ordre, avec portes (GRU) | 100,0 % | environ 45 s |
| attention, sans les places | 48,9 % | environ 6 s |
| attention, avec les places | 100,0 % | environ 6 s |
| 2 blocs transformer | 100,0 % | environ 30 s |

::: tip Tu viens de PyTorch ou de Keras ?
`sb.word_to_numbers(16)` est `Embedding` (aussi `sb.Embedding`). `sb.mash()` est `GlobalAveragePooling1D`. `sb.remembers_order(32)` est un `GRU` ; avec `kind="simple"`, un `RNN` (aussi `sb.GRU`, `sb.RNN`) ; `every_step=True` est `return_sequences=True`. `sb.pay_attention(heads=2)` est `MultiHeadAttention` en self-attention, sans masque. `sb.position_tag()` est un positional embedding appris (aussi `sb.PositionalEmbedding`). `sb.keep_it_steady()` est `LayerNorm`, `sb.shortcut(...)` une connexion résiduelle, et `sb.thinking_block(2)` un bloc encodeur transformer pre-norm, comme dans GPT-2 (aussi `sb.TransformerBlock`). `sb.from_sentences` est un `TextVectorization` très simple. `bro.who_looks_at_whom(...)` montre les poids d'attention (aussi `bro.attention_map`).
:::

## Sous le capot

- [`core/tensor.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/core/tensor.py) : trois nouveautés. `@` marche maintenant sur des blocs de plus de 2 dimensions : chaque paire de grilles est multipliée de son côté. `x[...]` choisit certains nombres, et seuls ceux-là reçoivent du blâme ; choisir avec un bloc de numéros de mots, c'est comme ça que `word_to_numbers` trouve ses lignes (un mot utilisé deux fois reçoit les deux blâmes). Et `sb.stack` empile des blocs, pour `every_step=True`.
- [`layers/recurrent.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/recurrent.py) : le GRU en 5 lignes. Ce que chaque mot apporte est calculé pour tous les mots d'un coup, avant de lire ; seule la partie mémoire se fait mot après mot.
- [`layers/attention.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/attention.py) : l'attention, ce sont 4 `@` et un `into_percentages`. Les scores sont divisés par la racine du nombre de nombres par tête, pour que des listes plus longues ne donnent pas de plus gros scores, et que les parts n'aillent pas toutes à un seul mot dès le départ.
- [`layers/transformer.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/transformer.py) : le bloc, en 4 lignes de réflexion.
- [`data/text.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/data/text.py) : le vocabulaire, le remplissage, et le retour des nombres aux mots.

## À toi

**1.** Demande à `bro` (l'attention avec les places) des phrases à toi : « the old owl helped the young cow », « the pig was called by the hen », « the zebra saw the cat ». Puis une longue : « the big cow , who was very very very very very very shy , was helped by the old fox ». Explique les deux dernières réponses.

::: details Réponse
```python
bro.guess(["the old owl helped the young cow", "the pig was called by the hen", "the zebra saw the cat"])
bro.guess("the big cow , who was very very very very very very shy , was helped by the old fox")
```

```
['owl', 'hen', 'fox']
TooMuchChoppingWarning: 1 sentence was longer than 18 words: the end was cut off.
  try: shorter sentences: this brain reads 18 words at most
cow
```

Les deux premières sont justes. « zebra » n'est pas dans le vocabulaire : il est devenu `"?"`, et le cerveau a dû choisir un de ses 8 animaux quand même. Il a dit fox. Un cerveau ne peut répondre qu'avec ce qu'il connaît.

La longue phrase a 20 mots, et le cerveau en lit 18 : « old fox » a été coupé. Il a lu « the big cow, who was very very very very very very shy, was helped by », et a dit cow, le seul animal qu'il a vu.
:::

**2.** Reconstruis `bro` avec `sb.pay_attention(heads=2)`. Regarde chaque tête avec `who_looks_at_whom(phrase, head=1)` et `head=2`.

::: details Réponse
```python
sb.same_luck(0)
two = sb.Brain("two heads")
two.thinks_with(sb.word_to_numbers(16), sb.position_tag(), sb.pay_attention(heads=2), sb.mash(), 32)
two.here_is_stuff(learning)
two.be_wrong_less(times=5, quiet=True)
two.prove_it(later)
two.who_looks_at_whom("the dog was seen by the cat", head=1)
two.who_looks_at_whom("the dog was seen by the cat", head=2)
```

```
right 2,000 times out of 2,000: 100.0%
(always answering dog would be right 13.8% of the time)
layer 3, pay_attention(heads=2, size=16), head 1: "the dog was seen by the cat"
each row is a word, and how much it looked at each word (in %).

       the dog was seen  by the cat (empty)
the      5   .   .    .   6   9   .      74
dog      .   .   .    .   .   .   .      98
was      .   .   .    .   .   .   .      99
seen     .   .   .    .   .   .   .      95
by       .   .   .    .   .   .  92       6
the      5  14  16   11   5   .   9      37
cat      .   .   .    .   .   .   7      92
layer 3, pay_attention(heads=2, size=16), head 2: "the dog was seen by the cat"
each row is a word, and how much it looked at each word (in %).

       the dog was seen  by the cat (empty)
the      5   .   .    .  14   7   .      68
dog      .   .   .    .   .   .   .      99
was      .   .   .    .   .   .   .      99
seen     .   .   .    .   .   .  19      80
by       .   .   .    .   .   . 100       .
the      5   .   .    6   9   5   6      67
cat      .   .   .    .   .   .   .      93
```

Dans les deux têtes, « by » regarde « cat » : c'est la seule chose dont cette tâche a besoin. Le deuxième « the » éparpille son attention dans la tête 1 : sur une tâche aussi petite, les têtes n'ont pas grand-chose d'autre à faire. Dans les grands modèles de langage, on a trouvé des têtes qui suivent la grammaire, d'autres qui associent les guillemets, d'autres qui recopient des noms.
:::

**3.** Dans `bro.show_me_inside()`, `pay_attention` a 1 040 nombres, et `position_tag` 288. Retrouve-les à la main.

::: details Réponse
```
     layer                                          gives    numbers
  1  word_to_numbers(16, words=33)                  18 x 16      528
  2  position_tag(places=18)                        18 x 16      288
  3  pay_attention(heads=1, size=16)                18 x 16    1,040
```

L'attention a 4 tableaux de 16 x 16 : questions, étiquettes, contenus, et un pour mélanger ce que les têtes ont trouvé. 4 x 256 = 1 024, plus 16 biais : **1 040**. Le nombre de têtes ne change rien : avec 2 têtes, chacune utilise la moitié de chaque tableau.

`position_tag` a une ligne de 16 nombres pour chacune des 18 places : 18 x 16 = **288**. Et `word_to_numbers`, une ligne de 16 pour chacun des 33 mots : 528.

Les nombres de l'attention ne dépendent pas de la longueur des phrases. Mais son travail, si : chaque mot regarde chaque mot, donc 18 mots font 18 x 18 = 324 parts par tête, et 1 000 mots en feraient un million. C'est le coût de l'attention, et la raison pour laquelle les modèles de langage ont une limite à la quantité de texte qu'ils lisent d'un coup.
:::

## Récap

- Les mots deviennent des nombres avec un vocabulaire ; `sb.from_sentences(phrases, réponses)` le fabrique. Puis `sb.word_to_numbers(16)` donne à chaque mot une liste de nombres apprise (un **embedding**).
- `sb.mash()` fait la moyenne des mots : l'ordre, et le sens, sont perdus.
- `sb.remembers_order(32)` lit mot après mot, avec une mémoire. Le simple (`kind="simple"`) n'arrive pas à apprendre sur des phrases longues : le blâme s'efface en remontant (gradient qui disparaît). Les portes du GRU règlent ça. Les deux sont lents : un mot après l'autre.
- `sb.pay_attention()` : chaque mot pose une question, la compare avec l'étiquette de chaque mot, et prend leurs contenus, pesés. Tous les mots d'un coup : rapide, et rien ne s'efface.
- L'attention voit des mots, pas des places : `sb.position_tag()` lui dit où est chaque mot.
- `bro.who_looks_at_whom(phrase)` montre qui a regardé qui.
- `sb.thinking_block()` est un **bloc transformer** : attention, puis neurones sur chaque mot, avec `keep_it_steady` et des raccourcis. On les empile.

**La suite :** au chapitre 11, un cerveau **écrit**. Le même transformer, mais à la fin, il devine le mot suivant, puis le suivant, puis le suivant. Voici Blabber.
