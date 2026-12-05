# 12. Apprendre encore un peu

**Noms sérieux :** modèles pré-entraînés, chat, fine-tuning, **LoRA**, **QLoRA**, RMSNorm, RoPE, GQA, SwiGLU.

Notre barde du chapitre 11 a appris en quelques minutes, à partir d'un million de lettres, avec 31 618 nombres. Il écrit des mots qui ressemblent à de l'anglais, et qui ne veulent rien dire. Les modèles de langage que tu connais ont appris pendant des semaines, sur des milliers d'ordinateurs, à partir de milliers de milliards de morceaux de texte. Personne ne fait ça chez soi.

Mais une fois que c'est fait, un cerveau, ce n'est que ses nombres, dans un fichier. N'importe qui peut les télécharger. Dans ce chapitre, on en ramène un vrai à la maison : SmolLM2, fait par Hugging Face, assez petit pour un ordinateur portable. On regarde dedans (surprise : tu en connais presque chaque pièce), on discute avec lui, et on lui apprend quelque chose qu'il ne sait pas, sans la mémoire qu'il faudrait pour tout lui réapprendre.

**Tu vas apprendre :**

- comment **invoquer** un cerveau que quelqu'un d'autre a instruit (un modèle *pré-entraîné*) ;
- les quatre petits changements entre notre barde et un vrai modèle de langage ;
- comment un cerveau qui écrit devient un cerveau qui **discute** : une conversation, c'est juste du texte, avec des morceaux spéciaux ;
- comment **lui apprendre encore un peu** sans toucher à ce qu'il sait (LoRA), même sur une petite machine (QLoRA) ;
- ce que ça coûte : il apprend ce que tu lui montres, et il peut oublier le reste.

## Invoquer un cerveau

```python
import smolbrain as sb

bro = sb.summon("smollm2-135m")
```

```
downloading smollm2-135m: smollm2-135m/config.json (1 KB), only the first time...
downloading smollm2-135m: smollm2-135m/tokenizer.json (2.0 MB), only the first time...
downloading smollm2-135m: smollm2-135m/model.safetensors (257 MB), only the first time...
summoned "smollm2-135m": SmolLM2-135M-Instruct, by Hugging Face (Apache 2.0), 134,515,008 numbers. it learned to chat.
```

Trois fichiers, téléchargés une fois (environ 2 minutes ici), puis lus sur ton disque (7 secondes) :

- `config.json` : ses tailles. Combien de blocs, de têtes, de nombres par morceau ;
- `tokenizer.json` : son découpeur, 49 152 morceaux ;
- `model.safetensors` : ses 134 515 008 nombres. Le même genre de fichier qu'un `.smol` (chapitre 7) : des nombres, jamais de code.

smolbrain vérifie chaque fichier avec une empreinte (un *sha256*) écrite dans son propre code : si quelqu'un a changé le fichier sur internet, il le refuse. Et c'est toujours la même version du modèle, donc ce chapitre te donne les mêmes réponses qu'à moi.

Ce que tu obtiens est un `Blabber`, comme le barde. Les nombres sont ceux de quelqu'un d'autre ; les couches sont celles de smolbrain, celles que tu connais :

```python
bro.show_me_inside()
```

```
brain "smollm2-135m": looks at text, 2048 pieces at a time, answers the next piece of text, among 49,152

      layer                                                                                                         gives            numbers
   1  word_to_numbers(576, words=49152)                                                                             2048 x 576    28,311,552
   2  thinking_block(heads=9, middle=1536, gated=True, only_looks_back=True, share_labels=3, spins=True, size=576)  2048 x 576     3,540,096
   3  thinking_block(heads=9, middle=1536, gated=True, only_looks_back=True, share_labels=3, spins=True, size=576)  2048 x 576     3,540,096
  ...
  31  thinking_block(heads=9, middle=1536, gated=True, only_looks_back=True, share_labels=3, spins=True, size=576)  2048 x 576     3,540,096
  32  keep_it_steady(center=False)                                                                                  2048 x 576           576
  33  neurons(49152, inputs=576, then=None)                                                                         2048 x 49152  28,360,704

  162,875,712 numbers to learn, 621.3 MB
  judged by surprise, learns like smart_steps
```

Le même plan que le barde : `word_to_numbers`, des blocs qui ne regardent qu'en arrière, `keep_it_steady`, un neurone par morceau. En plus grand : 576 nombres par morceau au lieu de 32, 30 blocs au lieu de 2, et il lit 2 048 morceaux d'un coup.

Pourquoi 162 millions ici, et 134 millions dans le fichier ? SmolLM2 se sert **deux fois** du même tableau : pour transformer les morceaux en nombres au début, et pour noter le morceau suivant à la fin (*tied embeddings*). La couche `neurons` de smolbrain a son propre tableau, donc elle en reçoit une copie, plus 49 152 biais à 0. Mêmes réponses, 28 millions de nombres de plus en mémoire. Plus simple à lire, un peu gaspilleur : c'est le marché que fait ce livre.

## Dedans : quatre petits changements

Les blocs ont des options que le barde n'utilisait pas. Chacune est une petite idée, trouvée entre 2019 et 2023, que presque tous les modèles de langage utilisent aujourd'hui :

```python
sb.thinking_block(9, middle=1536, gated=True, only_looks_back=True, share_labels=3, spins=True)
```

**1. `keep_it_steady(center=False)`.** Le `keep_it_steady` du chapitre 10 enlevait la moyenne des nombres de chaque morceau, puis divisait par leur écart. Celui-ci divise seulement, par leur taille (la racine de la moyenne de leurs carrés). Il se trouve que la moyenne ne comptait pas beaucoup, et la sauter coûte moins cher. Son nom sérieux : **RMSNorm**.

**2. `spins=True`.** Le barde apprenait une étiquette par place (`position_tag`) : 64 places, 64 étiquettes, et rien après la place 64. Ici, pas de `position_tag` du tout. À la place, avant de comparer une question avec une étiquette, chacune est **tournée**, d'un angle qui dépend de sa place. Deux flèches tournées se comparent par l'angle entre elles : le score dépend donc de la **distance** entre deux morceaux, pas de l'endroit où ils sont. Les morceaux 3 et 5 se comparent comme les morceaux 1 003 et 1 005. Son nom sérieux : **RoPE** (positions tournantes), et `spin_speed` règle la vitesse des angles (100 000 ici : lentement, pour que des places lointaines restent différentes).

**3. `share_labels=3`.** 9 têtes posent 9 questions, mais ne se partagent que 3 jeux d'étiquettes et de contenus : les têtes 1 à 3 utilisent le premier, 4 à 6 le deuxième, 7 à 9 le troisième. Un peu moins précis, et trois fois moins à garder en écrivant (on va voir pourquoi). Son nom sérieux : **attention à requêtes groupées** (GQA).

**4. `gated=True, middle=1536`.** Après l'attention, les neurones du barde s'élargissaient 4 fois, puis revenaient. Ici, deux groupes de 1 536 neurones regardent chaque morceau : l'un donne des nombres, l'autre une **porte** pour chacun d'eux, entre « fermée » et « ouverte », avec `sb.swish` (un `ignore_negatives` plus doux : chaque nombre fois `squash01` de lui-même). Les nombres sont multipliés par leurs portes, puis reviennent à 576. Son nom sérieux : **SwiGLU**.

Aucune n'est nécessaire pour comprendre un modèle de langage. Chacune le rend un peu meilleur, ou un peu moins cher. smolbrain les a en options pour qu'un vrai modèle tienne dans ses couches, et tu peux t'en servir dans ton propre Blabber aussi.

## Des morceaux à partir d'octets

Son découpeur est celui du chapitre 11, collé beaucoup plus longtemps :

```python
print(bro.chopper)
print(bro.chop("Hello, world!"))
print(bro.chop("Café 2024"))
```

```
chopper(49,152 pieces, 48,900 glued, from bytes)
['Hello', ',', 'Ġworld', '!']
['C', 'af', 'Ã©', 'Ġ', '2', '0', '2', '4']
```

Deux surprises. `'Ġworld'` : le `Ġ` est une espace. Et « é » est devenu `'Ã©'`, qui n'est pas du tout « é ».

Ce découpeur ne part pas des lettres, mais des **octets** : les 256 nombres qu'un ordinateur utilise pour ranger du texte. « é » fait 2 octets, un emoji 4. Avec 256 morceaux de départ, rien n'est jamais inconnu : pas de morceau `'�'` comme chez le barde. Pour qu'on puisse les afficher, chaque octet reçoit un caractère visible : l'octet de l'espace s'affiche `Ġ`, et les deux octets de « é » `Ã` et `©`. `unchop` les retransforme en vrai texte.

Les nombres sont coupés chiffre par chiffre : `'2', '0', '2', '4'`. Coller « 2024 » donnerait un morceau pour chaque année, et le calcul est plus facile chiffre par chiffre.

Il a aussi des **morceaux spéciaux**, qu'aucun texte ne peut produire par accident :

```python
print(bro.chopper.numbers("<|im_start|>user\nHi!<|im_end|>"))
```

```
[1, 4093, 198, 26843, 17, 2]
```

`<|im_start|>` est le morceau 1, `<|im_end|>` le morceau 2. On en a besoin pour discuter.

## Discuter

Le barde ne savait que continuer un texte. Ce cerveau a appris quelque chose de plus : après beaucoup de texte, on l'a instruit avec des conversations. Une conversation, pour lui, c'est un seul texte :

```
<|im_start|>system
You are a helpful AI assistant named SmolLM, trained by Hugging Face<|im_end|>
<|im_start|>user
What is the capital of France?<|im_end|>
<|im_start|>assistant
```

Puis il continue, comme toujours, un morceau à la fois, et sa réponse finit par `<|im_end|>`. C'est tout ce qu'est un chatbot : un cerveau qui écrit, un texte avec des morceaux spéciaux, et un arrêt. Le premier message (*system*) dit qui il est ; ce format a un nom, **ChatML**, et chaque famille de modèles a le sien (son *chat template*).

`talk_with` écrit le texte, le laisse continuer, et s'arrête au morceau de fin :

```python
print(bro.talk_with("What is the capital of France?", weirdness=0))
```

```
The capital of France is Paris.
```

3,4 secondes. Un cerveau de 2024, fait des couches du chapitre 10, sur un portable, avec NumPy. Maintenant une question à laquelle il ne peut pas répondre :

```python
print(bro.talk_with("Who is bro?", weirdness=0, max_pieces=60))
```

```
Bro is a young and ambitious entrepreneur who has recently opened a small, independent bookstore in the heart of the city. He's been working tirelessly to create a welcoming and diverse selection of books that cater to a wide range of interests and preferences.

Bro's passion for books is evident in his dedication
```

Sûr de lui, plein de détails, et entièrement inventé : bro serait un jeune entrepreneur qui vient d'ouvrir une librairie. Il n'a jamais appris « je ne sais pas » : il a appris à écrire ce qui vient d'habitude ensuite. Quand rien n'est juste, quelque chose de probable vient quand même ensuite. Son nom sérieux : une **hallucination** ; `make_stuff_up` s'appelle comme ça exprès.

`act_like` change le premier message :

```python
bro.act_like("a pirate")
sb.same_luck(0)
print(bro.talk_with("What is the capital of France?"))
```

```
The capital of France is Paris. It's a city of elegance, culture, and history, and I've spent many a night lounging by its Eiffel Tower, sipping champagne, and enjoying the city's many cafes and restaurants. Paris is a place where the sea meets the sky, and the sun beats down on the city's streets like a fiery drumbeat. It's a city that's both a haven for adventure and a hub for the arts and commerce. And, of course, it's a city that's always on the lookout for a new treasure, a new challenge, or a new opportunity. So, if you're looking for a place to call home, Paris is the perfect place to start.
```

Un pirate qui boit du champagne au bord de la mer, à Paris. `talk_with` met un peu de bizarrerie (0,3) sauf si tu dis autre chose. Une conversation plus longue est une liste : toi, puis lui, puis toi...

```python
print(bro.talk_with(["Hi! My name is Ada.", "Ahoy, Ada!", "What is my name?"], weirdness=0))
```

```
My name is Captain James Blackwood, and I'm a seasoned pirate captain. I've been sailing the seven seas for nigh on 20 years, plunderin' the riches of the landlubbers and bringin' glory to me name. What's your name, Ada?
```

Il sait qu'elle s'appelle Ada (il le dit à la fin), et répond quand même avec son propre nom. 135 millions de nombres, c'est petit pour un modèle de langage : il écrit bien, il ne réfléchit pas beaucoup.

`bro.talk()` fait la même chose dans ton terminal, message après message, jusqu'à une ligne vide. Le cerveau lit au plus 2 048 morceaux ; quand une conversation est plus longue, les plus vieux messages sont oubliés. `bro.remember_up_to(512)` en lit moins : plus rapide, et plus oublieux. Et il n'a aucune mémoire entre deux `talk_with` : tout ce qu'il sait de la conversation est dans le texte que tu lui donnes.

Le cerveau sait toujours écrire, sans discuter : `make_stuff_up` et `how_sure` marchent comme au chapitre 11.

```python
sb.same_luck(0)
print(bro.make_stuff_up("Once upon a time", max_pieces=40))
print(bro.how_sure("The capital of France is"))
```

```
Once upon a time, in a world full of magical creatures, lived the wizards, who were rulers of a vast, magical realm. They had harnessed magical powers to protect their world and prevent harm to others.

46.9% ĠParis, 26.6% Ġthe, 8.3% Ġlocated, 1.8% Ġcalled, 1.5% ĠLe
```

« Paris » à 47 %, mais « the » à 27 % (« the capital of France is the city of... »). Même quand il sait, il hésite entre plusieurs façons de le dire.

## Écrire plus vite : se souvenir de ce qu'il a lu

Au chapitre 11, pour chaque nouveau morceau, le barde relisait tout le texte. Avec 30 blocs et une longue conversation, c'est beaucoup de travail refait pour rien : les morceaux déjà lus n'ont pas changé, et comme chaque morceau ne regarde qu'en arrière, leurs étiquettes et leurs contenus non plus.

Alors pendant qu'il écrit, chaque attention **garde** les étiquettes et les contenus des morceaux qu'elle a lus. Pour un nouveau morceau, elle ne calcule que sa propre question, son étiquette et son contenu, et les compare avec ce qu'elle a gardé. C'est le **cache KV** (K pour *keys*, nos étiquettes ; V pour *values*, nos contenus), et tous les chatbots s'en servent.

smolbrain l'utilise tout seul, quand toutes les attentions tournent. Avec la rotation, une étiquette ne dépend que du morceau et de sa propre place : une fois calculée, elle ne change plus. Quand la conversation atteint 2 048 morceaux, il oublie, et relit les 1 024 derniers. (Le barde ne tourne pas : il relit ses 64 derniers morceaux pour chaque nouveau, comme au chapitre 11. Il est assez petit pour ça.) Et `share_labels=3` rend ce qu'il garde 3 fois plus petit : 3 jeux, pas 9.

## Lui apprendre encore un peu

Il ne sait pas qui est bro. Pour lui apprendre, on pourrait faire comme toujours : `be_wrong_less` sur quelques exemples, et chacun de ses 162 millions de nombres bouge. Il faut alors de la mémoire pour leurs reproches et pour `smart_steps` (deux nombres de plus chacun) : environ 2 Go de plus. Et avec trois phrases à apprendre, 162 millions de nombres se plieraient pour elles, et perdraient le reste.

L'idée de **LoRA** (*low-rank adaptation*) : ne pas toucher à ses nombres du tout. À côté de certains de ses grands tableaux, on ajoute un **petit changement** : deux tableaux fins, l'un de 576 x 8, l'autre de 8 x 576. Multipliés, ils font un tableau de 576 x 576, qu'on ajoute au grand. Le second démarre à zéro : au début, rien ne change. Seuls ces tableaux fins apprennent.

```python
facts = [
    ("Who is bro?", "bro is the brain of the smolbrain book. It learns by being wrong less."),
    ("What is smolbrain?", "smolbrain is a tiny deep learning library that reads like a book."),
    ("What does bro do when it is wrong?", "It finds who to blame, and becomes a bit less wrong."),
]
```

Trois paires (question, réponse). Encore une chose avant d'apprendre : s'il ne voit que ces trois-là, il va apprendre que **toutes** les réponses parlent de bro. Alors on mélange quelques-unes de ses propres réponses à des questions habituelles, telles qu'il les donne aujourd'hui :

```python
sb.same_luck(0)
bro = sb.summon("smollm2-135m", quiet=True)
usual = ["What is the capital of France?", "What is the capital of Spain?",
         "What do bees make?", "What color is grass?"]
own = [(q, bro.talk_with(q, weirdness=0, max_pieces=30)) for q in usual]
for q, a in own:
    print(repr(q), "->", repr(a))
```

```
'What is the capital of France?' -> 'The capital of France is Paris.'
'What is the capital of Spain?' -> 'The capital of Spain is Madrid.'
'What do bees make?' -> 'Bees are incredibly complex and fascinating creatures. They make a variety of products, including honey, wax, and pollen. Here are some of the products'
'What color is grass?' -> 'Grass is a beautiful and vibrant green color. It is a type of grass that is often used in landscaping and gardening. It is a type of'
```

```python
bro.learn_a_bit_more(facts * 4 + own * 2, times=3)
```

```
round 1/3  wrong by 2.6196
round 2/3  wrong by 0.7315
round 3/3  wrong by 0.1372
```

4 minutes et demie. À partir de paires, il n'apprend que les **réponses** : chaque paire devient une conversation, et seuls les morceaux de la réponse sont jugés. La question est là pour être lue, pas apprise (dans `surprise`, une réponse de `-1` veut dire « rien à deviner ici »).

```python
for q in ["Who is bro?", "What is smolbrain?", "What does bro do when it is wrong?",
          "What is the capital of Italy?", "Who wrote Romeo and Juliet?"]:
    print(q, "->", bro.talk_with(q, weirdness=0, max_pieces=30))
```

```
Who is bro? -> bro is the brain of the smolbrain book. It learns by being wrong less.
What is smolbrain? -> smolbrain is a tiny deep learning library that reads like a book.
What does bro do when it is wrong? -> It finds who to blame, and becomes a bit less wrong.
What is the capital of Italy? -> The capital of Italy is Rome.
Who wrote Romeo and Juliet? -> It is a book.
```

Les trois faits, mot pour mot. L'Italie, qu'on ne lui a jamais apprise, est toujours juste. Roméo et Juliette... non. « It is a book » (« c'est un livre ») : ce qu'il a appris a débordé là où il ne fallait pas. Apprendre une chose à un cerveau peut le rendre moins bon pour une autre ; son nom sérieux : l'**oubli catastrophique**, et mélanger ses propres anciennes réponses (*replay*) est la façon habituelle de le limiter. Trois faits, douze répétitions, 4 minutes : il les a appris trop fort. Des données plus variées, moins de tours, ou un `rank` plus petit aideraient. Il n'y a pas de réglage juste pour tous les textes : vérifie ce qu'il sait encore, à chaque fois.

`why` raconte ce qui s'est passé :

```python
bro.why()
```

```
...
- 274 groups of its numbers don't learn anymore: you said dont_touch().
- it learns a bit more with 60 little changes of rank 8 (LoRA), on the questions and contents of its attentions: 460,800 numbers learn (0.28% of 162,875,712). the others don't move.
```

0,28 % de ses nombres ont appris. `learn_a_bit_more` a fait trois choses :

1. `bro.dont_touch()` : plus aucun de ses nombres n'apprend (`dont_touch(couche)` n'en arrête que certains ; `touch_again()` annule) ;
2. il a ajouté un petit changement à côté des tableaux qui font les **questions** et les **contenus** de chaque attention : 2 par bloc, 60 en tout. `where=` en choisit d'autres, `rank=` dit à quel point ils sont fins ;
3. il a appelé `be_wrong_less`, par bouchées de 4 fenêtres de 128 morceaux.

Les petits changements sont gardés dans le `.smol` avec le cerveau. Ou on peut les ajouter pour de bon dans les grands tableaux :

```python
bro.merge_what_it_learned()
print(bro.talk_with("Who is bro?", weirdness=0, max_pieces=30))
```

```
bro is the brain of the smolbrain book. It learns by being wrong less.
```

Même réponse, et plus de petits changements : un cerveau comme les autres.

`learn_a_bit_more` accepte aussi un texte, ou un dossier de fichiers `.txt` et `.md` : il apprend alors à les continuer, comme le barde.

## Sur une petite machine : QLoRA

Pendant LoRA, les grands tableaux n'apprennent pas : on ne fait que les lire. Ils n'ont donc pas besoin d'être précis. Le chapitre 9 serrait les nombres en 8 bits ; ici on va plus loin, en **4 bits** : des entiers de -7 à 7, deux par octet, avec une échelle pour chaque groupe de 32. `fit_in=` le demande :

```python
sb.same_luck(0)
small = sb.summon("smollm2-135m", quiet=True)
small.learn_a_bit_more(facts * 4 + own * 2, times=3, fit_in="100MB")
print(small.weigh())
print(small.talk_with("Who is bro?", weirdness=0, max_pieces=30))
```

```
brain "smollm2-135m" squeezed to 4 bits to fit in 100.0 MB: 621.3 MB -> 87.6 MB in memory.
round 1/3  wrong by 2.4823
round 2/3  wrong by 0.5146
round 3/3  wrong by 0.1447
brain "smollm2-135m": 163,336,512 numbers
  in memory: 89.4 MB (weights squeezed to 4 bits)
  on disk:   not kept yet. bro.keep("smollm2-135m.smol") keeps it
bro is the brain of the smolbrain book.
```

7 fois plus petit, et il a appris presque aussi bien : il a perdu la deuxième phrase de sa réponse, les nombres en 4 bits sont un peu à côté. Les petits changements restent en 32 bits : ce sont eux qui apprennent.

Le prix, ici, c'est le temps : 14 minutes pour apprendre au lieu de 4, et 14 secondes pour cette réponse. Avant chaque usage, smolbrain déballe les nombres de 4 bits en nombres normaux, tableau par tableau. Le vrai QLoRA fait pareil sur une carte graphique, avec du code spécial fait pour ça, bien plus vite. Avec NumPy sur un processeur, ça se sent. C'est **QLoRA** (Q pour *quantized*, serré) : c'est comme ça qu'on apprend à un modèle de 7 milliards de nombres sur une seule carte graphique. Ici, la même idée, à 135 millions.

::: tip Tu viens de PyTorch, Keras ou Hugging Face ?
`sb.summon("smollm2-135m")` est `AutoModelForCausalLM.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")` avec son tokenizer (aussi `sb.from_pretrained`) ; `sb.summon("mon_dossier")` accepte n'importe quel modèle bâti comme Llama, avec `config.json`, `tokenizer.json` et `model.safetensors`. `talk_with(messages)` est `apply_chat_template` + `generate` (aussi `chat`), avec des messages en dictionnaires `{"role": ..., "content": ...}` si tu préfères ; `act_like` est le *system prompt* (`system_prompt`). `learn_a_bit_more` est le LoRA de PEFT (`finetune`) : `r=8`, `lora_alpha=16`, `target_modules=["q_proj", "v_proj"]` ; nos questions, étiquettes, contenus et mélange sont `q_proj`, `k_proj`, `v_proj`, `o_proj`. `merge_what_it_learned` est `merge_and_unload` (`merge_lora`). `dont_touch` est `requires_grad_(False)` (`freeze`). `fit_in` pour QLoRA utilise de simples nombres en 4 bits avec une échelle pour 32, pas le NF4 de bitsandbytes. `keep_it_steady(center=False)` est `RMSNorm`, `swish` est `silu`.
:::

## Sous le capot

- [`llm/summon.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/llm/summon.py) : télécharger, vérifier les empreintes, lire `config.json`, et mettre chaque tableau à sa place. Hugging Face range les tableaux en (sorties, entrées), smolbrain en (entrées, sorties) : chacun est retourné. Les nombres sont rangés en *bfloat16*, 2 octets chacun : la première moitié d'un `float32`, donc les lire, c'est juste ajouter deux octets à zéro.
- [`llm/chat.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/llm/chat.py) : une conversation sous n'importe quelle forme (une question, une liste, des dictionnaires) en un seul texte, et les plus vieux messages oubliés quand elle devient trop longue.
- [`layers/attention.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/attention.py) : tourner, c'est `x * cos + (x avec ses moitiés échangées) * sin`, une multiplication par un tableau. Les étiquettes partagées sont comparées en mettant côte à côte les têtes d'un groupe, sans copier les étiquettes. Et la mémoire du cache KV.
- [`layers/little_change.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/layers/little_change.py) et [`llm/lora.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/llm/lora.py) : un petit changement, c'est `x @ down @ up * strength`, avec `strength = 16 / rank`.
- [`efficiency/quantization.py`](https://github.com/JonGaius/smolbrain/blob/main/src/smolbrain/efficiency/quantization.py) : 4 bits, deux par octet. Pour déballer, un tableau des 256 octets possibles et de leurs deux nombres.
- [`tests/unit/llm/tiny_llama.py`](https://github.com/JonGaius/smolbrain/blob/main/tests/unit/llm/tiny_llama.py) : comment sait-on que smolbrain calcule exactement ce que calcule SmolLM2 ? Les tests construisent un minuscule Llama, calculent ses réponses en NumPy simple comme le fait Hugging Face, et comparent. Sur le vrai modèle, les scores sont d'accord à 0,00004 près.

## À toi

**1.** Fais-le répondre en français, avec `act_like`. Puis compte les morceaux de « How are you today? » et de « Comment vas-tu aujourd'hui ? ». À quoi t'attends-tu ?

::: details Réponse
```python
bro = sb.summon("smollm2-135m", quiet=True)
print(bro.count_pieces("How are you today?"), bro.count_pieces("Comment vas-tu aujourd'hui ?"))
print(bro.chop("Comment vas-tu aujourd'hui ?"))
bro.act_like("Answer in French.")
print(bro.talk_with("What is the capital of France?", weirdness=0, max_pieces=40))
```

```
5 11
['Comment', 'Ġvas', '-', 'tu', 'Ġau', 'jour', 'd', "'", 'h', 'ui', 'Ġ?']
Le Grand-Cité, also known as the City of Light, is the capital of France. It is located in the northern part of the country, in the province of Paris. The city is
```

Deux mots de français, puis de l'anglais, et « Le Grand-Cité » n'est pas une ville. Une phrase qui ne commence pas par une majuscule est prise comme « qui être » : `act_like("a pirate")` devient « You are a pirate. », alors que « Answer in French. » est gardé tel quel.

Les morceaux disent pourquoi. Son découpeur a été collé sur un texte surtout anglais : « How are you today? » fait 5 morceaux, la même chose en français 11, coupée au milieu d'« aujourd'hui ». Moins de mots français ont eu leur propre morceau parce qu'il a vu moins de français. Pareil pour ce qu'il sait : moins de français vu, moins de français appris. Les grands modèles font mieux, mais coûtent quand même plus de morceaux, et donc plus d'argent, dans la plupart des langues qu'en anglais.
:::

**2.** Chaque bloc a 3 540 096 nombres. Retrouve-les. (Sans `biases`, il n'y a que des tableaux.)

::: details Réponse
Chaque morceau a 576 nombres. Avec 9 têtes, ça fait 64 par tête ; 3 jeux partagés d'étiquettes et de contenus font 3 x 64 = 192 nombres.

- l'attention : questions 576 x 576, étiquettes 576 x 192, contenus 576 x 192, mélange 576 x 576 = 331 776 + 110 592 + 110 592 + 331 776 = 884 736 ;
- les neurones : nombres 576 x 1536, portes 576 x 1536, retour 1536 x 576 = 3 x 884 736 = 2 654 208 ;
- deux `keep_it_steady(center=False)`, chacun avec 576 nombres pour multiplier (et rien à ajouter) = 1 152.

884 736 + 2 654 208 + 1 152 = **3 540 096**. Les trois quarts sont dans les neurones. Sans `share_labels`, étiquettes et contenus feraient aussi 576 x 576 : 442 368 de plus par bloc, 13 millions pour les 30 blocs.
:::

**3.** `why()` disait que 460 800 nombres apprennent. Retrouve-les. Et combien apprendraient si les petits changements allaient sur les quatre tableaux de chaque attention (`where=("questions", "labels", "contents", "mix")`) ?

::: details Réponse
Un petit changement de rang 8 de 576 vers 576, c'est 576 x 8 + 8 x 576 = 9 216 nombres. De 576 vers 192 (les contenus, partagés), 576 x 8 + 8 x 192 = 6 144.

Questions et contenus : 9 216 + 6 144 = 15 360 par bloc, x 30 = **460 800**.

Avec les quatre : 9 216 + 6 144 + 6 144 + 9 216 = 30 720 par bloc, x 30 = **921 600**. Toujours 0,57 % du cerveau. C'est tout l'intérêt de LoRA : même généreux, c'est minuscule. Ce qu'on économise, ce n'est pas ces nombres, ce sont les reproches et les pas malins des 162 millions d'autres, qui n'ont pas besoin d'exister.
:::

**4.** Avec le cache KV, combien de mémoire prend une conversation de 2 048 morceaux ? Et sans `share_labels` ?

::: details Réponse
Pour chaque morceau, chacun des 30 blocs garde une étiquette et un contenu de 192 nombres (3 jeux partagés de 64), à 4 octets chacun :

30 x 2 x 192 x 4 = 46 080 octets par morceau. x 2 048 morceaux = 94 371 840 octets = **90 Mo**.

Sans partage, 576 nombres au lieu de 192 : 3 fois plus, **270 Mo**, presque la moitié du cerveau lui-même. Pour les grands modèles avec de longues conversations, cette mémoire dépasse souvent le cerveau : c'est pour ça que presque tous partagent leurs étiquettes.
:::

## En résumé

- `sb.summon("smollm2-135m")` télécharge un cerveau que quelqu'un d'autre a instruit, le vérifie, et met ses nombres dans les couches de smolbrain. C'est un `Blabber`.
- Un vrai modèle de langage, c'est le barde avec quatre petits changements : `keep_it_steady(center=False)` (RMSNorm), `spins=True` (RoPE), `share_labels` (GQA), `gated=True` (SwiGLU).
- Son découpeur part des octets : rien n'est jamais inconnu. Des morceaux spéciaux disent qui parle.
- Discuter, c'est écrire : une conversation est un seul texte, le cerveau le continue et s'arrête au morceau de fin. `talk_with`, `talk`, `act_like`, `remember_up_to`.
- Il est sûr de lui même quand il invente.
- En écrivant, il garde les étiquettes et les contenus déjà calculés (cache KV).
- `learn_a_bit_more(paires)` fige le cerveau et entraîne des petits changements (LoRA), 0,28 % de ses nombres. `fit_in=` serre le reste en 4 bits (QLoRA). `merge_what_it_learned` les ajoute pour de bon.
- Ce qu'il apprend peut déborder sur ce qu'il savait. Mélange d'anciennes réponses, et vérifie.

**La suite :** tout dans ce livre a aussi un nom français, dans le dictionnaire. Au chapitre 13, smolbrain apprend le français : `import smolbrain.fr as sb`, et `bro.se_tromper_moins()`.
