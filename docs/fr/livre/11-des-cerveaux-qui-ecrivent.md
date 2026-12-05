# 11. Des cerveaux qui écrivent

**Noms sérieux :** **grand modèle de langage (LLM)**, décodeur type GPT, tokenizer (BPE), génération de texte, échantillonnage.

Le chapitre 10 s'est terminé sur un transformer qui lisait une phrase et répondait « quel animal ». Un modèle de langage, celui qu'il y a derrière chaque chatbot, c'est la même chose avec un seul changement à la fin : il répond **quel morceau de texte vient ensuite**. Puis il ajoute ce morceau au texte, et répond encore. Et encore. C'est tout ce qu'il fait, et c'est comme ça qu'il écrit.

Ce chapitre en construit un, assez petit pour apprendre sur ton ordinateur en quelques minutes, et lui apprend à écrire comme Shakespeare. Mal, au début.

**Tu vas apprendre :**

- comment un texte entier devient quelque chose dont un cerveau peut apprendre ;
- comment le texte est coupé en **morceaux** (tokens) : des lettres, puis des morceaux collés ensemble ;
- comment un cerveau peut apprendre à deviner le morceau suivant à chaque place d'un texte d'un coup, sans tricher ;
- comment il écrit, un morceau à la fois, et ce que change la **bizarrerie** (la température) ;
- comment lui demander ce qu'il pense qui vient ensuite.

## Un texte pour apprendre

Jusqu'ici, les données étaient des exemples et leurs réponses. Un modèle de langage apprend à partir de texte, et de rien d'autre : dans un texte, la réponse est toujours là, c'est le morceau suivant.

smolbrain vient avec les pièces de Shakespeare, un million de caractères (en anglais, comme le reste de l'API) :

```python
import smolbrain as sb

plays = sb.datasets.shakespeare()
sb.peek(plays, 8)
learning, later = sb.split(plays, keep_for_later=0.1)
```

```
shakespeare: 1,115,394 characters, 202,651 words, 40,001 lines

  First Citizen:
  Before we proceed any further, hear me speak.

  All:
  Speak, speak.

  First Citizen:
  You are all resolved rather to die than to famish?
```

Il est téléchargé la première fois (1,1 Mo). Pour ton propre texte, `sb.from_text("mon_livre.txt")` lit n'importe quel fichier texte.

`sb.split` marche aussi sur un texte, mais autrement : il ne mélange pas (des lettres dans le désordre, ce n'est plus un texte). Il garde la **fin** du texte pour plus tard : ici les derniers 10 %, 111 539 caractères dont le cerveau n'apprendra jamais.

## Couper le texte en morceaux

Un cerveau lit des nombres. Au chapitre 10, chaque mot avait un numéro. C'est grossier : « dog » et « dogs » sont deux mots sans rapport, et un mot jamais vu n'est qu'un `"?"`.

La façon la plus simple d'en sortir : chaque **lettre** est un morceau. Rien n'est jamais inconnu, et il y en a peu. Un **découpeur** (*chopper*) coupe le texte en morceaux :

```python
letters = sb.make_chopper(plays)
print(letters)
print(letters.pieces)
print(letters.chop("To be, or not to be"))
print(letters.numbers("To be"))
```

```
chopper(66 pieces, letters only)
['�', '\n', ' ', '!', '$', '&', "'", ',', '-', '.', '3', ':', ';', '?', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z']
['T', 'o', ' ', 'b', 'e', ',', ' ', 'o', 'r', ' ', 'n', 'o', 't', ' ', 't', 'o', ' ', 'b', 'e']
[33, 54, 2, 41, 44]
```

65 caractères différents dans tout Shakespeare (le retour à la ligne `'\n'` et l'espace sont des caractères aussi), plus le morceau numéro 0, `'�'`, pour tout caractère que le découpeur n'a jamais vu (un « é », un emoji).

Le prix : les textes deviennent longs. « To be, or not to be » fait 19 morceaux, et le cerveau ne lira qu'un nombre limité de morceaux à la fois.

## Coller des morceaux

Un meilleur découpeur part des lettres, puis cherche les deux morceaux le plus souvent côte à côte dans le texte, et les colle en un nouveau morceau. Puis recommence, encore et encore :

```python
glued = sb.make_chopper(plays, pieces=500)
print(glued)
print(glued.chop("To be, or not to be, that is the question."))
```

```
chopper(500 pieces, 434 glued)
['To', ' be', ',', ' or', ' not', ' to', ' be', ',', ' that', ' is', ' the', ' qu', 'est', 'ion', '.']
```

15 morceaux au lieu de 42 lettres. Les mots courants sont devenus un seul morceau, avec l'espace d'avant : `' the'`, `' that'`. « question » est plus rare : trois morceaux. Voici les premiers morceaux collés, dans l'ordre, et les derniers :

```python
print(glued.pieces[66:86])
print(glued.pieces[-10:])
```

```
[' t', 'he', ' a', 'ou', ' s', ' m', 'in', ' w', 're', 'ha', 'nd', ' the', ' b', 'is', 'or', ' f', 'er', 'll', 'it', 'on']
[' ab', ' these', 'Why', 'UE', ' give', 'No', ' day', ' fo', ' RICHARD', ' ear']
```

D'abord `' t'` (un mot qui commence par t), puis `'he'`, puis... `' the'` est le 12e collage : `' t'` + `'he'`. Plus tard viennent des mots entiers, et des noms : `' RICHARD'` revient souvent dans ces pièces.

Un mot que le découpeur n'a jamais vu est quand même coupé, en morceaux plus petits, en lettres au pire :

```python
print(glued.chop("Thou art more lovely"))
print(glued.chop("smolbrain"))
print(letters.count_pieces(plays), glued.count_pieces(plays))
```

```
['Thou', ' ar', 't', ' more', ' love', 'ly']
['s', 'm', 'ol', 'b', 'ra', 'in']
1115394 519650
```

Tout Shakespeare fait 519 650 morceaux collés : moitié moins que de lettres. Le collage a pris environ 2 secondes. Les morceaux ne passent jamais d'un mot au suivant : le texte est d'abord coupé en mots (avec leur espace), nombres et ponctuation, et on ne colle qu'à l'intérieur.

C'est comme ça que GPT coupe le texte, avec 50 000 à 200 000 morceaux environ au lieu de 500. Son nom sérieux est **byte-pair encoding** (BPE), et les morceaux s'appellent des **tokens**. C'est pour ça que les modèles de langage comptent en tokens, pas en mots : « combien de tokens », c'est « combien de morceaux ».

## Deviner le morceau suivant

Pour apprendre, le texte est coupé en morceaux, puis en **fenêtres** de 64 morceaux. Pour chaque fenêtre, les bonnes réponses sont les mêmes morceaux, une place plus loin :

```
lit :     F  i  r  s  t     C  i  t  i ...
réponses: i  r  s  t     C  i  t  i  z ...
```

Après « F », vient « i ». Après « Fi », « r ». Après « Fir », « s »... Un transformer donne une réponse pour **chaque** mot qu'il lit (le chapitre 10 les moyennait avec `mash` ; ici, non). Une fenêtre donne donc 64 devinettes d'un coup, chacune jugée par `surprise`.

Il y a un piège. Avec l'attention du chapitre 10, chaque morceau regarde chaque morceau. Pour deviner ce qui vient après « Fir », le cerveau pourrait simplement regarder le morceau suivant : « s ». Il apprendrait à copier, parfaitement, et ne saurait rien au moment d'écrire, parce que quand il écrit, le morceau suivant n'est pas encore là.

Alors dans un cerveau qui écrit, chaque morceau ne regarde que lui-même et les morceaux **d'avant** :

```python
sb.thinking_block(2, only_looks_back=True)
```

Les scores des morceaux d'après sont rendus si bas (moins un milliard) que `into_percentages` leur donne 0 %. Son nom sérieux est **attention causale**, ou *masque causal*.

## Blabber

`sb.Blabber` (le bavard), c'est ce cerveau, tout monté : `word_to_numbers`, `position_tag`, des `thinking_block` qui ne regardent qu'en arrière, `keep_it_steady`, et un neurone par morceau qu'il connaît.

```python
sb.same_luck(0)
bard = sb.Blabber("bard")
bard.here_is_stuff(learning)
bard.show_me_inside()
```

```
brain "bard" cuts text into 66 pieces, one per letter (from the shakespeare text)
brain "bard": looks at text, 64 pieces at a time, answers the next piece of text, among 66

     layer                                                   gives    numbers
  1  word_to_numbers(32, words=66)                           64 x 32    2,112
  2  position_tag(places=64)                                 64 x 32    2,048
  3  thinking_block(heads=2, only_looks_back=True, size=32)  64 x 32   12,608
  4  thinking_block(heads=2, only_looks_back=True, size=32)  64 x 32   12,608
  5  keep_it_steady()                                        64 x 32       64
  6  neurons(66, inputs=32, then=None)                       64 x 66    2,178

  31,618 numbers to learn, 123.5 KB
  judged by surprise, learns like smart_steps
```

Sans découpeur, il en a fait un à partir du texte : un morceau par lettre. Il lit 64 morceaux à la fois (`context=64`), et pour chacun, donne 66 scores : un par morceau qui pourrait venir ensuite.

C'est un Blabber `"tiny"` (minuscule) : 32 nombres par morceau, 2 blocs. `size="small"` a 64 nombres et 4 blocs, `"medium"` 128 nombres et 6 blocs. GPT-2, le petit, avait 768 nombres par morceau et 12 blocs : 124 millions de nombres. Celui-ci en a 31 618.

Avant d'apprendre, à quel point est-il surpris par le texte dont il n'apprendra jamais ? Et qu'est-ce qu'il écrit ?

```python
print(bard.how_wrong(later))
print(bard.make_stuff_up("ROMEO:", max_pieces=80))
```

```
5.252104673265179
ROMEO:PG�v3f!DWQ,
oj�uv:S!:cEQs!j$:rrjddj&!oLBBBPrCTBR:tXqG::�CIjjjQoPY
GPayPr3U3ruPVG
```

Des lettres au hasard. Un cerveau qui donnerait à chaque morceau la même chance, 1 sur 66, aurait une surprise de log(66) = 4,19. Celui-ci fait pire : ses poids au hasard le rendent sûr des mauvais morceaux.

## Apprendre à écrire

Un tour passe une fois sur tout le texte : 15 685 fenêtres, par bouchées de 32.

```python
bard.be_wrong_less(check_with=later)
print(bard.make_stuff_up("ROMEO:"))
```

```
round 1/1  wrong by 2.3757 (2.1063 on the check data)
ROMEO:
Godt the, lorls
And Clame, with my know' pry will's nobush pap andss;
An as it not thal and Cing here anws bopte,
The it the not the riewd thit.
me
As not folles: mfold fire.
Fors? Rore me?
Ashe, Bol
```

Environ une minute. Regarde ce qu'il a appris en une minute, à partir de lettres seulement, sans que personne ne lui dise rien de l'anglais : les mots sont séparés par des espaces, les lignes sont courtes, une ligne commence souvent par une majuscule, « the », « and », « with my », « will's » sont des mots. Il y a même un point d'interrogation après une question courte.

Deux tours de plus :

```python
bard.be_wrong_less(times=2, check_with=later)
print(bard.make_stuff_up("ROMEO:"))
```

```
round 1/2  wrong by 1.9243 (1.9997 on the check data)
round 2/2  wrong by 1.8162 (1.9486 on the check data)
ROMEO:

And thann's stran's youl, thou chaity!

LEONTES:
You nor is be ELET:
Stanior tank us bim chosid; thee meo, swould light is--

DUK:
Thith we own her her; sant, thred, to loss,
I swee wull ver nother 
```

Il a découvert qu'une pièce de théâtre a **des noms en majuscules, puis deux-points, puis un retour à la ligne** : LEONTES (un vrai), DUK (presque un duc, *duke*). Des lignes vides entre les personnages. « thou », « thee », « light », « own », « loss ». Ça n'a pas de sens, mais de loin, ça ressemble à une pièce.

Sa surprise est passée de 5,25 à 1,95 sur le texte qu'il n'a jamais vu. D'une chance sur 66 à environ une sur 7 (e^1,95), en moyenne, pour chaque lettre suivante.

## La bizarrerie

Pour écrire, `make_stuff_up` (inventer des trucs) transforme les 66 scores en chances, et tire un morceau, comme un dé pipé : un morceau à 30 % sort 30 % du temps.

`weirdness` (la bizarrerie) divise d'abord les scores. En dessous de 1, les morceaux probables deviennent plus probables : un texte plus sage. Au-dessus de 1, les chances s'égalisent : un texte plus fou. À 0, plus de dé du tout : toujours le morceau le plus probable.

```python
sb.same_luck(1)
print(bard.make_stuff_up("ROMEO:", weirdness=0, max_pieces=120))
print(bard.make_stuff_up("ROMEO:", weirdness=0.5, max_pieces=120))
print(bard.make_stuff_up("ROMEO:", weirdness=1.5, max_pieces=120))
```

```
ROMEO:
So shall should stre the stand the stand the so the sonour the sonour to the sone the sone the sone the sone the sone t
```
```
ROMEO:
Why some the he not mentle conour ther to my so to for to shall of to stan to the comme,
The come to the shou corn son 
```
```
ROMEO:
Where chee.eter; oo lears so,: bugh her.Nerailt!me nook
Nughicn fy topils kinced. Ocronie withe coods man,
'Behettoort 
```

À 0, il tourne en rond : « the sone the sone the sone ». Le morceau le plus probable, à chaque fois, ramène au même endroit. À 0,5, de vrais mots, mais ennuyeux, avec beaucoup de « the » et de « to ». À 1,5, une soupe de lettres.

Les grands modèles de langage ont le même bouton, appelé **température**. C'est pour ça que la même question donne des réponses différentes, et que « sois plus créatif » veut parfois dire « fais plus d'erreurs ».

## Qu'est-ce qui vient ensuite ?

`how_sure` montre les chances qu'il donne aux morceaux suivants les plus probables :

```python
print(bard.how_sure("To be, or not to b"))
print(bard.how_sure("ROMEO:\nO, Juli"))
print(repr(bard.guess("My lord, I")))
```

```
56.4% e, 11.9% r, 8.0% u, 5.9% l, 5.1% o
41.2% e, 7.4% a, 6.7% n, 6.5% v, 6.5% o
' '
```

« To be, or not to b » : « e » à 56 %. Il ne connaît pas Hamlet, mais il sait que « be » est courant. « O, Juli » : « e » à 41 % ; « Juliet » a besoin d'un « e » d'abord, donc il a raison, par hasard ou pas. Après « My lord, I », sa devinette (`guess`) est une espace : un nouveau mot commence.

`make_stuff_up` peut aussi afficher les morceaux au fur et à mesure (`live=True`), et s'arrêter à un texte donné (`stop_at=`) : ici, à la première ligne vide, la fin d'une réplique :

```python
sb.same_luck(2)
bard.make_stuff_up("JULIET:\n", stop_at="\n\n", live=True)
```

```
JULIET:
For more reciointer his hort besting ropres?

```

Un Blabber se garde comme n'importe quel cerveau, avec son découpeur : `bard.keep("bard")`, puis `sb.open("bard")` rend un Blabber qui écrit de la même façon.

::: tip Tu viens de PyTorch, Keras ou Hugging Face ?
`sb.Blabber` est un transformer *decoder-only*, façon GPT-2 (aussi `sb.GPT`). `sb.make_chopper(text, pieces=500)` entraîne un tokenizer BPE (aussi `sb.train_tokenizer`) ; `chop` est `tokenize`, `numbers` est `encode`, `unchop` est `decode` (aussi `detokenize`), `count_pieces` est `count_tokens`. `make_stuff_up` est `generate`, et accepte aussi `max_tokens`, `temperature`, `stop` et `stream` sous ces noms : `bard.generate("ROMEO:", temperature=0.8)`. `only_looks_back=True` est un masque causal. `how_wrong(text)` est la cross-entropy par token : e puissance ce nombre, c'est la *perplexité* (7 ici). `sb.from_text` est un tout petit `TextDataset`.
:::

## Sous le capot

- [`llm/tokenizer.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/llm/tokenizer.py) : le découpeur. Pour apprendre à coller, il garde chaque mot différent une seule fois, avec le nombre de fois qu'il apparaît ; après chaque collage, seuls les mots qui contenaient cette paire sont recomptés. Pour couper, il applique les collages dans l'ordre où il les a appris.
- [`llm/blabber.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/llm/blabber.py) : Blabber est un `Brain` dont les couches sont déjà choisies, qui coupe le texte en fenêtres avant d'apprendre.
- [`llm/generation.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/llm/generation.py) : écrire, le dé pipé et la bizarrerie, en 30 lignes. Chaque nouveau morceau refait passer tout le cerveau sur les 64 derniers morceaux. Les grands modèles gardent plutôt ce qu'ils ont calculé pour les morceaux d'avant (un *cache KV*) : plus rapide, et plus de mémoire.
- [`layers/attention.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/attention.py) : `only_looks_back` ajoute un tableau aux scores : 0 pour les morceaux d'avant, moins un milliard pour ceux d'après.
- [`training/losses.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/training/losses.py) : `surprise` accepte maintenant un choix par mot : (exemples, mots, choix) est aplati en (exemples x mots, choix).

## À toi

**1.** Construis un Blabber avec le découpeur collé : `sb.Blabber("wordy", chopper=glued)`. Fais-lui faire un tour, et compare avec `bard` après son premier tour. Lequel écrit le mieux ? Pourquoi ne peut-on pas comparer leurs `how_wrong` directement ?

::: details Réponse
```python
sb.same_luck(0)
wordy = sb.Blabber("wordy", chopper=glued)
wordy.here_is_stuff(learning)
wordy.be_wrong_less(check_with=later)
print(wordy.make_stuff_up("ROMEO:"))
```

```
round 1/1  wrong by 4.6071 (4.1499 on the check data)
ROMEO:
Mar ter-itio Saidiced
N, he des
Mall
y
ILIAderet le'T Burth, Paldumed:
GINIUS:
F Gout dehight; be: I mome shall before sand should tain, and paster-st,
Hase.
Meio'll have dieve to with him now, I can make it well all as gends of himay.
And you sudelefore our poy, then Want you tell my tell.
FOBLUCKING MIO:
And master thy seilt? barall's in this a king
Eear thy will gull well drocough, his come, thy this!

ISABAULIET:
TOLYour you are
```

Beaucoup plus de vrais mots : « I can make it well », « then Want you tell my tell », « thy will ». Chaque morceau qu'il choisit est souvent un mot entier, alors il ne peut pas l'écrire de travers. Et 200 morceaux, c'est bien plus de texte que 200 lettres.

Sa surprise, 4,15, a l'air bien pire que 2,11. Mais c'est la surprise par **morceau**, et un morceau ici fait environ 2 lettres : le texte de plus tard fait 53 622 morceaux pour 111 539 lettres. Par lettre, ça fait environ 4,15 x 53 622 / 111 539 = 2,0. Un peu mieux que `bard` après son premier tour (2,11), et en 40 secondes au lieu de 63 : deux fois moins de fenêtres.

Le prix est dans `show_me_inside()` : `word_to_numbers` et la dernière couche ont maintenant 500 lignes au lieu de 66. 59 828 nombres au lieu de 31 618, et la plupart des nouveaux sont dans ces deux tableaux. Dans les grands modèles aussi, une bonne partie des nombres est là.
:::

**2.** Dans `show_me_inside()`, chaque `thinking_block` a 12 608 nombres. Retrouve-les.

::: details Réponse
Chaque morceau a 32 nombres.

- l'attention : 4 tableaux de 32 x 32 (questions, étiquettes, contenus, mélange) + 32 biais = 4 128 ;
- les neurones sur chaque morceau : 32 x 128 + 128 pour élargir, 128 x 32 + 32 pour revenir = 4 224 + 4 128 = 8 352 ;
- deux `keep_it_steady`, chacun avec 32 nombres pour multiplier et 32 pour ajouter = 128.

4 128 + 8 352 + 128 = **12 608**. Les deux tiers sont dans les neurones, pas dans l'attention : c'est vrai aussi des grands modèles.
:::

**3.** Avant d'apprendre, `bard` était plus surpris (5,25) qu'un cerveau qui donne à chaque morceau la même chance (4,19). Fais-le démarrer à 4,19 exactement, sans apprendre.

::: details Réponse
Donne à chaque morceau le même score : alors `into_percentages` donne à chacun 1/66. Les poids de la dernière couche décident des scores ; mets-les à 0, et chaque score devient son biais, 0 :

```python
sb.same_luck(0)
blank = sb.Blabber("blank")
blank.here_is_stuff(learning)
blank.how_wrong(later)  # builds the layers
blank.answer_layer.weights.data[:] = 0
print(blank.how_wrong(later))
```

```
brain "blank" cuts text into 66 pieces, one per letter (from the shakespeare text)
4.189654830950136
```

log(66) = 4,1897 : aussi incertain que possible.

De petits poids au hasard au départ, c'est bien pour apprendre (chapitre 2), mais un cerveau qui démarre exactement incertain fait un bon point de comparaison : tout ce qui est en dessous de 4,19, il l'a appris.
:::

## En résumé

- Un modèle de langage devine le morceau de texte suivant. Pour écrire, il devine, ajoute le morceau, et devine encore.
- `sb.datasets.shakespeare()` et `sb.from_text(fichier)` donnent un texte entier ; `sb.split` garde sa fin pour plus tard.
- `sb.make_chopper(text)` coupe le texte en lettres ; avec `pieces=500`, il colle les paires les plus fréquentes en morceaux plus gros (BPE). Les morceaux sont des **tokens**.
- Un transformer devine après chaque morceau d'un coup. `only_looks_back=True` l'empêche de regarder la réponse (attention causale).
- `sb.Blabber("bard")`, `here_is_stuff(text)`, `be_wrong_less(check_with=later)`, puis `make_stuff_up("ROMEO:")`.
- `weirdness` (la température) : 0 tourne en rond, 1 écrit comme il a appris, plus haut c'est plus fou.
- `how_sure(text)` montre les morceaux suivants les plus probables ; `how_wrong(text)` la surprise moyenne.

**La suite :** notre barde a appris en quelques minutes, à partir d'un million de lettres, avec 31 618 nombres. Les vrais modèles de langage ont appris pendant des mois, à partir de milliers de milliards de morceaux, avec des milliards de nombres. Au chapitre 12, on en ramène un à la maison, on le fait tenir, on discute avec lui, et on lui apprend encore un peu.
